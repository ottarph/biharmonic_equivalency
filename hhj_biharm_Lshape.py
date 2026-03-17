import numpy as np

import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import ufl
from mpi4py import MPI
import basix.ufl

from functools import reduce

import matplotlib.pyplot as plt

comm = MPI.COMM_WORLD


cell_type = [
    dfx.mesh.CellType.triangle,
    dfx.mesh.CellType.quadrilateral,
][0]
N = 40


p = 3
m = 1

UNIFORM_LOAD = True

BC_TYPE = "Clamped"
# BC_TYPE = "SimplySupported"

square_mesh = dfx.mesh.create_unit_square(comm, N, N,
                                   cell_type=cell_type,
                                #    diagonal=dfx.mesh.DiagonalType.crossed,
                                   )

def L_func(x):
    return np.logical_not(np.logical_and(
        np.greater(x[0], 0.5),
        np.greater(x[1], 0.5)
    ))

# def L_func(x):
#     return np.full(x.shape[1], True, dtype=bool)

L_entities = dfx.mesh.locate_entities(square_mesh, square_mesh.topology.dim, L_func)

mesh, *_ = dfx.mesh.create_submesh(square_mesh, square_mesh.topology.dim, L_entities)
mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim - 1)
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

tdim = mesh.topology.dim
fdim = tdim - 1
mesh.topology.create_connectivity(fdim, tdim)



k = dfx.fem.Constant(mesh, 0.5)
x_ufl = ufl.SpatialCoordinate(mesh)
if BC_TYPE == "Clamped":
    u_exact = k * ufl.sin(2 * np.pi * x_ufl[0])**2 * ufl.sin(2 * np.pi * x_ufl[1])**2
elif BC_TYPE == "SimplySupported":
    u_exact = k * ufl.sin(2 * np.pi * x_ufl[0]) * ufl.sin(2 * np.pi * x_ufl[1])

g_exact = ufl.dot(ufl.grad(u_exact), ufl.FacetNormal(mesh))
f_exact = -ufl.div(ufl.grad(-ufl.div(ufl.grad(u_exact))))



if UNIFORM_LOAD:
    f_exact = dfx.fem.Constant(mesh, 1.0)
    g_exact = dfx.fem.Constant(mesh, 0.0)

val = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form(g_exact**2 * ufl.ds)))
print(f"||g_exact||_L^2(boundary): {val:.2e}")




Uspace = dfx.fem.functionspace(mesh, ("CG", p+m))
Sigma_el = basix.ufl.element("HHJ", mesh.basix_cell(), p, shape=(2, 2))
Sigmaspace = dfx.fem.functionspace(mesh, Sigma_el)
print(Sigma_el)

uh = dfx.fem.Function(Uspace, name="u")
sigmah = dfx.fem.Function(Sigmaspace, name="sigma")
print(f"{uh.x.array.shape = }, {sigmah.x.array.shape = }")


u_bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
u_bc_dofs = dfx.fem.locate_dofs_topological(Uspace, fdim, u_bc_ents)
u_D = dfx.fem.Function(Uspace)
if not UNIFORM_LOAD:
    u_D.interpolate(dfx.fem.Expression(u_exact, Uspace.element.interpolation_points))
u_bc = dfx.fem.dirichletbc(u_D, u_bc_dofs)

S_bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
S_bc_dofs = dfx.fem.locate_dofs_topological(Sigmaspace, fdim, S_bc_ents)
S_D = dfx.fem.Function(Sigmaspace)
S_D.x.array[:] = 0.0
S_bc = dfx.fem.dirichletbc(S_D, S_bc_dofs)

bcs = [u_bc]

MixedSpace = ufl.MixedFunctionSpace(Sigmaspace, Uspace)
sigma, u = ufl.TrialFunctions(MixedSpace)
tau, v = ufl.TestFunctions(MixedSpace)

n = ufl.FacetNormal(mesh)


a  = ufl.inner(sigma, tau) * ufl.dx

a += -ufl.inner(tau, ufl.grad(ufl.grad(u))) * ufl.dx
a += ufl.avg(ufl.dot(ufl.dot(tau, n), n)) * ufl.jump(ufl.grad(u), n) * ufl.dS
a +=         ufl.dot(ufl.dot(tau, n), n) * ufl.dot(ufl.grad(u), n) * ufl.ds

a += -ufl.inner(sigma, ufl.grad(ufl.grad(v))) * ufl.dx
a += ufl.avg(ufl.dot(ufl.dot(sigma, n), n)) * ufl.jump(ufl.grad(v), n) * ufl.dS
a +=         ufl.dot(ufl.dot(sigma, n), n) * ufl.dot(ufl.grad(v), n) * ufl.ds



a += dfx.fem.Constant(mesh, 0.0) * ufl.inner(u, v) * ufl.dx  # To ensure u appears in the matrix



L  = -ufl.inner(f_exact, v) * ufl.dx
L += ufl.inner(dfx.fem.Constant(mesh, ((0.0, 0.0), (0.0, 0.0))), tau) * ufl.dx  # To ensure tau appears in the rhs
L += dfx.fem.Constant(mesh, 0.0) * v * ufl.dx  # To ensure v appears in the rhs



if BC_TYPE == "Clamped":
    # Do not need to remove the boundary integral containing ufl.dot(ufl.grad(u), n) 
    # because the test function component tau_nn is free on the boundary, thus leaving
    # the boundary integral forces homogeneous neumann.

    # a -=         ufl.dot(ufl.dot(tau, n), n) * ufl.dot(ufl.grad(u), n) * ufl.ds
    
    L -= ufl.dot(ufl.dot(tau, n), n) * g_exact * ufl.ds

if BC_TYPE == "SimplySupported":
    # Remove boundary integral from b_term because dot(dot(sigma, n), n) == h on boundary.
    a -= ufl.dot(ufl.dot(sigma, n), n) * ufl.dot(ufl.grad(v), n) * ufl.ds
    # Also for test function, since we apply a Dirichlet bc on the normal-normal component of sigma:
    a -= ufl.dot(ufl.dot(tau, n), n) * ufl.dot(ufl.grad(u), n) * ufl.ds
    # Also enforce this condition strongly:
    bcs.append(S_bc)
    # pass



print(f"{u_D.x.array.max() = }")


a_b, L_b = ufl.extract_blocks(a), ufl.extract_blocks(L)
linprob = dfpetsc.LinearProblem(a_b, L_b, bcs=bcs, petsc_options_prefix="hhj_biharm_",
    petsc_options={
    "ksp_type": "preonly", "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_error_if_not_converged": True,
    # "mat_mumps_icntl_14": 200,
    # "ksp_monitor": None,)
    },
    # kind="nest",
    )


linprob.solve()
sigmah, uh = linprob.u
uh.name = "uh_hhj"


policy = dfx.io.VTXMeshPolicy.update
out_path = "output/hhj_biharmonic.bp"
writer = dfx.io.VTXWriter(comm, out_path, [uh], mesh_policy=policy)

S_write_space = dfx.fem.functionspace(mesh, ("DG", p, (2, 2)))
sigma_write = dfx.fem.Function(S_write_space, name="sigma")
writer_S = dfx.io.VTXWriter(comm, "output/hhj_biharmonic_sigma.bp", [sigma_write], mesh_policy=policy)

VisSpace = dfx.fem.functionspace(mesh, ("DG", 2))
vis = dfx.fem.Function(VisSpace)
writer_vis = dfx.io.VTXWriter(mesh.comm, "output/hhj_biharmonic_vis.bp", [vis], mesh_policy=policy)


writer.write(0)


sigma_write.interpolate(dfx.fem.Expression(sigmah, S_write_space.element.interpolation_points))
writer_S.write(0)

vis.interpolate(dfx.fem.Expression(-ufl.div(ufl.grad(uh)), VisSpace.element.interpolation_points))
writer_vis.write(0)
vis.interpolate(dfx.fem.Expression(-ufl.tr(sigmah), VisSpace.element.interpolation_points))
writer_vis.write(1)

t = ufl.as_vector([-n[1], n[0]])

s_nn = ufl.dot(ufl.dot(sigmah, n), n)
s_nt = ufl.dot(ufl.dot(sigmah, n), t)
s_tn = ufl.dot(ufl.dot(sigmah, t), n)
s_tt = ufl.dot(ufl.dot(sigmah, t), t)



s_nn_jump = ufl.jump(s_nn)
s_nt_jump = ufl.jump(s_nt)
s_tn_jump = ufl.jump(s_tn)
s_tt_jump = ufl.jump(s_tt)

s_nn_avg = ufl.avg(s_nn)
s_nt_avg = ufl.avg(s_nt)
s_tn_avg = ufl.avg(s_tn)
s_tt_avg = ufl.avg(s_tt)


s_nn_jump_l2 = dfx.fem.assemble_scalar(dfx.fem.form(s_nn_jump**2 * ufl.dS))
s_nt_jump_l2 = dfx.fem.assemble_scalar(dfx.fem.form(s_nt_jump**2 * ufl.dS))
s_tt_jump_l2 = dfx.fem.assemble_scalar(dfx.fem.form(s_tt_jump**2 * ufl.dS))
s_nn_avg_l2 = dfx.fem.assemble_scalar(dfx.fem.form(s_nn_avg**2 * ufl.dS))
s_nt_avg_l2 = dfx.fem.assemble_scalar(dfx.fem.form(s_nt_avg**2 * ufl.dS))
s_tt_avg_l2 = dfx.fem.assemble_scalar(dfx.fem.form(s_tt_avg**2 * ufl.dS))
print(f"s_nn jump L2 norm: {s_nn_jump_l2**0.5:.2e}")
print(f"s_nt jump L2 norm: {s_nt_jump_l2**0.5:.2e}")
print(f"s_tt jump L2 norm: {s_tt_jump_l2**0.5:.2e}\n")
print(f"s_nn avg  L2 norm: {s_nn_avg_l2**0.5:.2e}")
print(f"s_nt avg  L2 norm: {s_nt_avg_l2**0.5:.2e}")
print(f"s_tt avg  L2 norm: {s_tt_avg_l2**0.5:.2e}\n")


s_n = ufl.dot(sigmah, n)
s_n_jump = ufl.jump(s_n)
s_n_avg = ufl.avg(s_n)
s_n_jump_l2 = dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(s_n_jump, s_n_jump) * ufl.dS))
s_n_avg_l2 = dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(s_n_avg, s_n_avg) * ufl.dS))
print(f"s_n jump L2 norm: {s_n_jump_l2**0.5:.2e}")
print(f"s_n avg  L2 norm: {s_n_avg_l2**0.5:.2e}\n")


error_L2 = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form((uh - u_exact)**2 * ufl.dx)))
error_H1 = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(ufl.grad(uh - u_exact), ufl.grad(uh - u_exact)) * ufl.dx)))
print(f"L2 error: {error_L2:.2e}")
print(f"H1 error: {error_H1:.2e}")
uh.x.array[:] = 0.0
uh.interpolate(dfx.fem.Expression(u_exact, Uspace.element.interpolation_points))

writer.write(1)


if BC_TYPE == "SimplySupported":
    # Check that the normal-normal component of sigmah is close to zero on the boundary.
    s_nn_l2_bd = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form((s_nn)**2 * ufl.ds)))
    print(f"s_nn L2 norm: {s_nn_l2_bd:.2e}")

if BC_TYPE == "Clamped":
    # Check that the grad(u) . n is close to zero on the boundary in an L2 sense.
    grad_u_n_L2 = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form(ufl.dot(ufl.grad(uh), n)**2 * ufl.ds)))
    print(f"grad(u) . n L2 norm: {grad_u_n_L2:.2e}")


writer.close()

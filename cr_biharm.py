import numpy as np
import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import ufl

from mpi4py import MPI
import matplotlib.pyplot as plt

N = 40

p = 3

BC_type = "Clamped"
# BC_type = "SimplySupported"

UNIFORM_LOAD = True

cell_type = [
    dfx.mesh.CellType.triangle,
    dfx.mesh.CellType.quadrilateral,
][0]
square_mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=cell_type)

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





print(f"{BC_type = }, {N = }, {p = }")

Uspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
Vspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
MixedSpace = ufl.MixedFunctionSpace(Uspace, Vspace)

x = ufl.SpatialCoordinate(mesh)
k = dfx.fem.Constant(mesh, 0.5)
if BC_type == "Clamped":
    u_exact = k * ufl.sin(2 * np.pi * x[0])**2 * ufl.sin(2 * np.pi * x[1])**2
elif BC_type == "SimplySupported":
    u_exact = k * ufl.sin(2 * np.pi * x[0]) * ufl.sin(2 * np.pi * x[1])
v_exact = -ufl.div(ufl.grad(u_exact))
f = -ufl.div(ufl.grad(v_exact))
g = ufl.dot(ufl.grad(u_exact), ufl.FacetNormal(mesh))



if UNIFORM_LOAD:
    f = dfx.fem.Constant(mesh, 1.0)
    g = dfx.fem.Constant(mesh, 0.0)


u, v = ufl.TrialFunctions(MixedSpace)
du, dv = ufl.TestFunctions(MixedSpace)


a  = ufl.inner(ufl.grad(u), ufl.grad(dv)) * ufl.dx
a -= v * dv * ufl.dx
a += ufl.inner(ufl.grad(v), ufl.grad(du)) * ufl.dx
a += dfx.fem.Constant(mesh, 0.0) * u * du * ufl.dx


L  = f * du * ufl.dx
L += dfx.fem.Constant(mesh, 0.0) * dv * ufl.dx


if BC_type == "Clamped":
    L += g * dv * ufl.ds


bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs_U = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
bc_dofs_V = dfx.fem.locate_dofs_topological(Vspace, mesh.topology.dim - 1, bc_ents)
u_D = dfx.fem.Function(Uspace)
v_D = dfx.fem.Function(Vspace)
u_bc = dfx.fem.dirichletbc(u_D, bc_dofs_U)
v_bc = dfx.fem.dirichletbc(v_D, bc_dofs_V)

if not UNIFORM_LOAD:
    u_D.interpolate(dfx.fem.Expression(u_exact, Uspace.element.interpolation_points))
    v_D.interpolate(dfx.fem.Expression(v_exact, Vspace.element.interpolation_points))


petsc_pref = "L_biharm_"
petsc_opts = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_error_if_not_converged": True,
    "mat_mumps_icntl_14": 200,
}



bcs = [u_bc]
if BC_type == "SimplySupported":
    bcs.append(v_bc)


problem = dfpetsc.LinearProblem(ufl.extract_blocks(a), ufl.extract_blocks(L), 
                                bcs=bcs, petsc_options=petsc_opts, petsc_options_prefix=petsc_pref)

uh, vh = problem.solve()
uh.name = "u_cr"
vh.name = "v"

L2_error = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form((uh - u_exact)**2 * ufl.dx)))
print(f"L2 error: {L2_error:.2e}")

H1_error = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(ufl.grad(uh - u_exact), ufl.grad(uh - u_exact)) * ufl.dx)))
print(f"H1 error: {H1_error:.2e}")

print(f"{np.abs(uh.x.array[:]).max() = :.2e}")
print(f"{np.abs(vh.x.array[:]).max() = :.2e}")

policy = dfx.io.VTXMeshPolicy.update
outpath = "output/L_biharmonic.bp"
writer = dfx.io.VTXWriter(mesh.comm, outpath, [uh, vh], mesh_policy=policy)
writer.write(0)

writer.close()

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
square_mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=cell_type,
                                          ghost_mode=dfx.mesh.GhostMode.shared_facet)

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

Uspace = dfx.fem.functionspace(mesh, ("CG", p))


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

# Close to 2e1 gives results that are close to HHJ on simply supported uniform load, 
# but the parameter has a large effect on the solution. 
# Note: this was before adding the p-dependence in alpha.
alpha = dfx.fem.Constant(mesh, 8.0e+0)


h = ufl.CellDiameter(mesh)
n = ufl.FacetNormal(mesh)
h_avg = (h("+") + h("-")) / 2.0


u = ufl.TrialFunction(Uspace)
du = ufl.TestFunction(Uspace)



a  = ufl.div(ufl.grad(u)) * ufl.div(ufl.grad(du)) * ufl.dx
a += alpha * p**2 / h_avg * ufl.jump(ufl.grad(u), n) * ufl.jump(ufl.grad(du), n) * ufl.dS
a -= ufl.avg(ufl.div(ufl.grad(u))) * ufl.jump(ufl.grad(du), n) * ufl.dS
a -= ufl.avg(ufl.div(ufl.grad(du))) * ufl.jump(ufl.grad(u), n) * ufl.dS

L  = f * du * ufl.dx


if BC_type == "Clamped":
    a += -ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(du), n) * ufl.ds
    a += -ufl.div(ufl.grad(du)) * ufl.dot(ufl.grad(u), n) * ufl.ds

    beta = alpha / h
    a += beta * ufl.dot(ufl.grad(u), n) * ufl.dot(ufl.grad(du), n) * ufl.ds


bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs_U = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
u_D = dfx.fem.Function(Uspace)
u_bc = dfx.fem.dirichletbc(u_D, bc_dofs_U)

if not UNIFORM_LOAD:
    u_D.interpolate(dfx.fem.Expression(u_exact, Uspace.element.interpolation_points))


petsc_pref = "L_biharm_dg_"
petsc_opts = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_error_if_not_converged": True,
    # "mat_mumps_icntl_14": 200,
}

bcs = [u_bc]


problem = dfpetsc.LinearProblem(a, L, bcs=bcs, petsc_options=petsc_opts, petsc_options_prefix=petsc_pref)


uh = problem.solve()
uh.name = "u_dg"

L2_error = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form((uh - u_exact)**2 * ufl.dx)))
print(f"L2 error: {L2_error:.2e}")

H1_error = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(ufl.grad(uh - u_exact), ufl.grad(uh - u_exact)) * ufl.dx)))
print(f"H1 error: {H1_error:.2e}")


print(f"{np.abs(uh.x.array[:]).max() = :.2e}")


VisSpace = dfx.fem.functionspace(mesh, ("DG", 2))
vis = dfx.fem.Function(VisSpace)

policy = dfx.io.VTXMeshPolicy.update
outpath = "output/L_biharmonic_dg.bp"
writer = dfx.io.VTXWriter(mesh.comm, outpath, [uh], mesh_policy=policy)

outpath_vis = "output/L_biharmonic_dg_vis.bp"
writer_vis = dfx.io.VTXWriter(mesh.comm, outpath_vis, [vis], mesh_policy=policy)

vis.interpolate(dfx.fem.Expression(ufl.div(ufl.grad(uh)), VisSpace.element.interpolation_points))

writer.write(0)
writer_vis.write(0)



writer.close()
writer_vis.close()

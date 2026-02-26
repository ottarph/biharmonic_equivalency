import numpy as np
import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import ufl

from mpi4py import MPI
import matplotlib.pyplot as plt

p = 2
N = 40

assert N % 2 == 0, "N must be even to align with reentrant corner."

SCHWARZ_ITERS = 20

BC_type = "Clamped"
# BC_type = "SimplySupported"
# assert BC_type == "SimplySupported"

UNIFORM_LOAD = True

cell_type = [
    dfx.mesh.CellType.triangle,
    dfx.mesh.CellType.quadrilateral,
][0]


petsc_opts = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_error_if_not_converged": True,
    # "mat_mumps_icntl_14": 200,
}


square_mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=cell_type)

def L_func(x):
    return np.logical_not(np.logical_and(
        np.greater(x[0], 0.5),
        np.greater(x[1], 0.5)
    ))
def tall_func(x):
    return np.less_equal(x[0], 0.5)
def wide_func(x):
    return np.less_equal(x[1], 0.5)

L_entities = dfx.mesh.locate_entities(square_mesh, square_mesh.topology.dim, L_func)
tall_entities = dfx.mesh.locate_entities(square_mesh, square_mesh.topology.dim, tall_func)
wide_entities = dfx.mesh.locate_entities(square_mesh, square_mesh.topology.dim, wide_func)

L_mesh, *_ = dfx.mesh.create_submesh(square_mesh, square_mesh.topology.dim, L_entities)
L_mesh.topology.create_connectivity(L_mesh.topology.dim, L_mesh.topology.dim - 1)
L_mesh.topology.create_connectivity(L_mesh.topology.dim - 1, L_mesh.topology.dim)

tall_mesh, *_ = dfx.mesh.create_submesh(square_mesh, square_mesh.topology.dim, tall_entities)
tall_mesh.topology.create_connectivity(tall_mesh.topology.dim, tall_mesh.topology.dim - 1)
tall_mesh.topology.create_connectivity(tall_mesh.topology.dim - 1, tall_mesh.topology.dim)

wide_mesh, *_ = dfx.mesh.create_submesh(square_mesh, square_mesh.topology.dim, wide_entities)
wide_mesh.topology.create_connectivity(wide_mesh.topology.dim, wide_mesh.topology.dim - 1)
wide_mesh.topology.create_connectivity(wide_mesh.topology.dim - 1, wide_mesh.topology.dim)


L_cells_in_L       = dfx.mesh.locate_entities(L_mesh, L_mesh.topology.dim, L_func)
L_cells_in_tall    = dfx.mesh.locate_entities(tall_mesh, tall_mesh.topology.dim, L_func)
L_cells_in_wide    = dfx.mesh.locate_entities(wide_mesh, wide_mesh.topology.dim, L_func)
tall_cells_in_L    = dfx.mesh.locate_entities(L_mesh, L_mesh.topology.dim, tall_func)
tall_cells_in_tall = dfx.mesh.locate_entities(tall_mesh, tall_mesh.topology.dim, tall_func)
tall_cells_in_wide = dfx.mesh.locate_entities(wide_mesh, wide_mesh.topology.dim, tall_func)
wide_cells_in_L    = dfx.mesh.locate_entities(L_mesh, L_mesh.topology.dim, wide_func)
wide_cells_in_tall = dfx.mesh.locate_entities(tall_mesh, tall_mesh.topology.dim, wide_func)
wide_cells_in_wide = dfx.mesh.locate_entities(wide_mesh, wide_mesh.topology.dim, wide_func)

print(f"{len(L_cells_in_L)       = }")
print(f"{len(L_cells_in_tall)    = }")
print(f"{len(L_cells_in_wide)    = }")
print(f"{len(tall_cells_in_L)    = }")
print(f"{len(tall_cells_in_tall) = }")
print(f"{len(tall_cells_in_wide) = }")
print(f"{len(wide_cells_in_L)    = }")
print(f"{len(wide_cells_in_tall) = }")
print(f"{len(wide_cells_in_wide) = }")


tall_not_wide_cells_in_L = np.setdiff1d(tall_cells_in_L, wide_cells_in_L)
wide_not_tall_cells_in_L = np.setdiff1d(wide_cells_in_L, tall_cells_in_L)
tall_not_wide_cells_in_tall = np.setdiff1d(tall_cells_in_tall, wide_cells_in_tall)
wide_not_tall_cells_in_tall = np.setdiff1d(wide_cells_in_tall, tall_cells_in_tall)
tall_not_wide_cells_in_wide = np.setdiff1d(tall_cells_in_wide, wide_cells_in_wide)
wide_not_tall_cells_in_wide = np.setdiff1d(wide_cells_in_wide, tall_cells_in_wide)
print(f"{len(tall_not_wide_cells_in_L) = }")
print(f"{len(wide_not_tall_cells_in_L) = }")


def get_problem(mesh, pref):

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

    Uspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
    Vspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
    MixedSpace = ufl.MixedFunctionSpace(Uspace, Vspace)


    u, v = ufl.TrialFunctions(MixedSpace)
    du, dv = ufl.TestFunctions(MixedSpace)

    a  = ufl.inner(ufl.grad(u), ufl.grad(dv)) * ufl.dx
    a -= v * dv * ufl.dx
    a += ufl.inner(ufl.grad(v), ufl.grad(du)) * ufl.dx
    a += dfx.fem.Constant(mesh, 0.0) * u * du * ufl.dx


    load  = f * du * ufl.dx
    load += dfx.fem.Constant(mesh, 0.0) * dv * ufl.dx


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

    bcs = [u_bc]
    if BC_type == "SimplySupported":
        bcs.append(v_bc)
    if BC_type == "Clamped":
        load += g * dv * ufl.ds

    problem = dfpetsc.LinearProblem(ufl.extract_blocks(a), ufl.extract_blocks(load),
                    bcs=bcs, petsc_options=petsc_opts, petsc_options_prefix=f"biharm_{pref}")

    return {"problem": problem, "Uspace": Uspace, "Vspace": Vspace, "u_exact": u_exact, "v_exact": v_exact, 
            "bcs": bcs, "u_D": u_D, "v_D": v_D, "uh": problem.u[0], "vh": problem.u[1]}



L_bundle = get_problem(L_mesh, "L_")
tall_bundle = get_problem(tall_mesh, "tall_")
wide_bundle = get_problem(wide_mesh, "wide_")



# Test interpolation

uh_tall = tall_bundle["uh"]
uh_wide = wide_bundle["uh"]
uh_L = L_bundle["uh"]

uh_tall.interpolate(dfx.fem.Expression(tall_bundle["u_exact"], tall_bundle["Uspace"].element.interpolation_points))
print(f"{dfx.fem.assemble_scalar(dfx.fem.form((uh_tall**2 * ufl.dx))):.2e}")



# cells0 – Cells in mesh associated with u0 (uh_tall) to interpolate over. If None then all cells are interpolated over.
# cells1 – Cells in the mesh associated with self to interpolate over. If None, then taken to be the same cells as cells0. 
# If cells1 is not None, then it must have the same length as cells0.
uh_L.interpolate(uh_tall, cells0=tall_cells_in_tall, cells1=tall_cells_in_L)
print(f"{dfx.fem.assemble_scalar(dfx.fem.form((uh_L**2 * ufl.dx))):.2e}")

uh_wide.interpolate(uh_L, cells0=wide_cells_in_L, cells1=L_cells_in_wide)
print(f"{dfx.fem.assemble_scalar(dfx.fem.form((uh_wide**2 * ufl.dx))):.2e}")

uh_tall.x.array[:] = 0.0
uh_tall.interpolate(uh_wide, cells0=tall_cells_in_wide, cells1=wide_cells_in_tall)
print(f"{dfx.fem.assemble_scalar(dfx.fem.form((uh_tall**2 * ufl.dx))):.2e}")

uh_tall.interpolate(uh_wide, cells0=tall_cells_in_wide, cells1=wide_cells_in_tall)
print(f"{dfx.fem.assemble_scalar(dfx.fem.form((uh_tall**2 * ufl.dx))):.2e}")

uh_tall.interpolate(uh_wide, cells0=tall_cells_in_wide, cells1=wide_cells_in_tall)
print(f"{dfx.fem.assemble_scalar(dfx.fem.form((uh_tall**2 * ufl.dx))):.2e}")


L_bundle["uh"].name = "uh_L"
L_bundle["vh"].name = "vh_L"
policy = dfx.io.VTXMeshPolicy.update
outpath = "output/L_biharmonic_schwarz_cr_simply_supported.bp"
writer = dfx.io.VTXWriter(square_mesh.comm, outpath, [L_bundle["uh"], L_bundle["vh"]], mesh_policy=policy)

for i_schwarz in range(SCHWARZ_ITERS):
    print(f"Schwarz iteration {i_schwarz}")

    # Set up correct bcs for tall problem
    tall_bundle["u_D"].interpolate(wide_bundle["uh"], 
                        cells0=tall_cells_in_wide, cells1=wide_cells_in_tall)
    tall_bundle["v_D"].interpolate(wide_bundle["vh"], 
                        cells0=tall_cells_in_wide, cells1=wide_cells_in_tall)

    # Solve tall problem
    tall_bundle["problem"].solve()

    # Set up correct bcs for wide problem
    wide_bundle["u_D"].interpolate(tall_bundle["uh"], 
                        cells0=wide_cells_in_tall, cells1=tall_cells_in_wide)
    wide_bundle["v_D"].interpolate(tall_bundle["vh"], 
                        cells0=wide_cells_in_tall, cells1=tall_cells_in_wide)

    # Solve wide problem
    wide_bundle["problem"].solve()

    # Interpolate back to L problem
    # First the solution from only tall problem
    L_bundle["uh"].interpolate(tall_bundle["uh"], cells0=tall_not_wide_cells_in_tall, cells1=tall_not_wide_cells_in_L)
    L_bundle["vh"].interpolate(tall_bundle["vh"], cells0=tall_not_wide_cells_in_tall, cells1=tall_not_wide_cells_in_L)

    # Then the solution from the wide problem
    L_bundle["uh"].interpolate(wide_bundle["uh"], cells0=wide_cells_in_wide, cells1=wide_cells_in_L)
    L_bundle["vh"].interpolate(wide_bundle["vh"], cells0=wide_cells_in_wide, cells1=wide_cells_in_L)

    writer.write(i_schwarz)

writer.close()


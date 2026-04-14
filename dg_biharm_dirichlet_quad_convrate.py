import numpy as np
import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import ufl

from mpi4py import MPI
import matplotlib.pyplot as plt


BC_type = "Clamped"
BC_type = "SimplySupported"
BC_type = "PartClamp"

def part_clamp_marker(x):
    return np.isclose(x[1], 1.0)

p = 2
alpha_0_val = 2e0

errors = []

for N in [2, 4, 8, 16, 32, 64]:
    square_mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=dfx.mesh.CellType.quadrilateral,
                                            ghost_mode=dfx.mesh.GhostMode.shared_facet)

    def L_func(x):
        return np.logical_not(np.logical_and(
            np.greater(x[0], 0.5),
            np.greater(x[1], 0.5)
        ))
    def L_func(x):
        return np.full(x.shape[1], True, dtype=bool)

    L_entities = dfx.mesh.locate_entities(square_mesh, square_mesh.topology.dim, L_func)

    mesh, *_ = dfx.mesh.create_submesh(square_mesh, square_mesh.topology.dim, L_entities)
    mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim - 1)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)


    marks ={"clamp": 1, "simpl": 2}
    clamp_ents = dfx.mesh.locate_entities_boundary(mesh, 1, part_clamp_marker)
    simpl_ents = np.setdiff1d(dfx.mesh.exterior_facet_indices(mesh.topology), clamp_ents)
    marked_facets = np.hstack([clamp_ents, simpl_ents])
    marked_values = np.hstack([np.full_like(clamp_ents, marks["clamp"]),
                            np.full_like(simpl_ents, marks["simpl"]),])
    sorted_facets = np.argsort(marked_facets)
    facet_tag = dfx.mesh.meshtags(
        mesh, 1, marked_facets[sorted_facets], marked_values[sorted_facets]
    )

    
    # These measures are needed everywhere the custom facet area and penalization parameters are used.

    dx_mesh = ufl.Measure("dx", domain=mesh)

    ds_mesh = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tag)
    ds_clamp = ds_mesh(marks["clamp"])
    ds_simpl = ds_mesh(marks["simpl"])
    
    dS_mesh = ufl.Measure("dS", domain=mesh)


    print(f"{BC_type = }, {N = }, {p = }")
    Uspace = dfx.fem.functionspace(mesh, ("CG", p))


    x = ufl.SpatialCoordinate(mesh)
    k = dfx.fem.Constant(mesh, 0.5)
    u_exact = k * ufl.exp(-5 * ((x[0] - 0.5)**2 + (x[1] - 0.5)**2))
    v_exact = -ufl.div(ufl.grad(u_exact))
    f = -ufl.div(ufl.grad(v_exact))
    g_u = u_exact
    g_du = ufl.dot(ufl.grad(u_exact), ufl.FacetNormal(mesh))
    g_ddu = v_exact


    from dg_optpar import get_dg_penalty_parameters_quadrilateral, compute_cell_volumes, compute_facet_areas
    vol = compute_cell_volumes(mesh)
    h, entity_map = compute_facet_areas(mesh)
    alpha, alpha_boundary = get_dg_penalty_parameters_quadrilateral(mesh, alpha_0_val, p, vol, h)
    n = ufl.FacetNormal(mesh)


    u = ufl.TrialFunction(Uspace)
    du = ufl.TestFunction(Uspace)


    a  = ufl.div(ufl.grad(u)) * ufl.div(ufl.grad(du)) * ufl.dx

    a -= ufl.avg(ufl.div(ufl.grad(u))) * ufl.jump(ufl.grad(du), n) * ufl.dS
    a -= ufl.avg(ufl.div(ufl.grad(du))) * ufl.jump(ufl.grad(u), n) * ufl.dS
    
    a += alpha / h("+") * ufl.jump(ufl.grad(u), n) * ufl.jump(ufl.grad(du), n) * dS_mesh

    L  = f * du * ufl.dx

    if BC_type == "Clamped":
        a += -ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(du), n) * ufl.ds
        a += -ufl.div(ufl.grad(du)) * ufl.dot(ufl.grad(u), n) * ufl.ds

        a += alpha_boundary / h * ufl.dot(ufl.grad(u), n) * ufl.dot(ufl.grad(du), n) * ds_mesh

        L += -ufl.div(ufl.grad(du)) * g_du * ufl.ds
        L += alpha_boundary / h * g_du * ufl.dot(ufl.grad(du), n) * ds_mesh


    if BC_type == "SimplySupported":

        L -= g_ddu * ufl.dot(ufl.grad(du), n) * ufl.ds

        
    if BC_type == "PartClamp":
        a += -ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(du), n) * ds_clamp
        a += -ufl.div(ufl.grad(du)) * ufl.dot(ufl.grad(u), n) * ds_clamp
        a += alpha_boundary / h * ufl.dot(ufl.grad(u), n) * ufl.dot(ufl.grad(du), n) * ds_clamp

        L += -ufl.div(ufl.grad(du)) * g_du * ds_clamp
        L += alpha_boundary / h * g_du * ufl.dot(ufl.grad(du), n) * ds_clamp

        L -= g_ddu * ufl.dot(ufl.grad(du), n) * ds_simpl


    bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
    bc_dofs_U = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
    u_D = dfx.fem.Function(Uspace)
    u_D.interpolate(dfx.fem.Expression(g_u, Uspace.element.interpolation_points))
    u_bc = dfx.fem.dirichletbc(u_D, bc_dofs_U)


    petsc_pref = "L_biharm_dg_"
    petsc_opts = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
        # "mat_mumps_icntl_14": 200,
    }

    bcs = [u_bc]

    problem = dfpetsc.LinearProblem(a, L, bcs=bcs, entity_maps=[entity_map],
                                    petsc_options=petsc_opts, petsc_options_prefix=petsc_pref)


    uh = problem.solve()
    uh.name = "u"

    L2_error = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form((uh - u_exact)**2 * dx_mesh)))
    print(f"L2 error: {L2_error:.2e}")

    H1_error = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(ufl.grad(uh - u_exact), ufl.grad(uh - u_exact)) * dx_mesh)))
    print(f"H1 error: {H1_error:.2e}")

    print(f"{np.abs(uh.x.array[:]).max() = :.2e}")
    errors.append((N, L2_error, H1_error))


policy = dfx.io.VTXMeshPolicy.update
writer = dfx.io.VTXWriter(mesh.comm, "output/dg_biharm_dirichlet_convrate.bp", [uh], mesh_policy=policy)
writer.write(0.0)

rates = []
for i in range(1, len(errors)):
    N1, L2_error1, H1_error1 = errors[i-1]
    N2, L2_error2, H1_error2 = errors[i]
    rate_L2 = np.log(L2_error1 / L2_error2) / np.log(N2 / N1)
    rate_H1 = np.log(H1_error1 / H1_error2) / np.log(N2 / N1)
    rates.append((N2, rate_L2, rate_H1))
print("\nConvergence rates:")
for N, rate_L2, rate_H1 in rates:
    print(f"N={N}: L2 rate = {rate_L2:.2f}, H1 rate = {rate_H1:.2f}")

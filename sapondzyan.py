import numpy as np
import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import ufl
import basix.ufl


def L_func(x):
    return np.logical_not(np.logical_and(
        np.greater(x[0], 0.5),
        np.greater(x[1], 0.5)
    ))


def part_clamp_marker(x):
    return np.logical_or(
        np.logical_and.reduce([np.isclose(x[0], 0.5), np.greater_equal(x[1], 0.5), np.less_equal(x[1], 1.0)]),
        np.logical_and.reduce([np.isclose(x[1], 0.5), np.greater_equal(x[0], 0.5), np.less_equal(x[0], 1.0)]),
    )

PART_CLAMP_BOUNDS = [0.5, 1.0]
def part_clamp_marker(x):
    return np.logical_or(
        np.logical_and.reduce([
            np.isclose(x[0], PART_CLAMP_BOUNDS[0]), 
            np.greater_equal(x[1], PART_CLAMP_BOUNDS[0]), 
            np.less_equal(x[1], PART_CLAMP_BOUNDS[1]),
            ]),
        np.logical_and.reduce([
            np.isclose(x[1], PART_CLAMP_BOUNDS[0]), 
            np.greater_equal(x[0], PART_CLAMP_BOUNDS[0]), 
            np.less_equal(x[0], PART_CLAMP_BOUNDS[1]), 
            ]),
    )


mms_u_ex = {
    # Chosen so that the corresponding boundary conditions are homogeneous.
    "Clamped": lambda x: ufl.sin(2 * np.pi * x[0])**2 * ufl.sin(2 * np.pi * x[1])**2,
    "SimplySupported": lambda x: ufl.sin(2 * np.pi * x[0]) * ufl.sin(2 * np.pi * x[1]),
    # This one is only homogeneous in du/dn and -\Delta u for \Gamma_c and \Gamma_s respectively.
    "PartClamp": lambda x: ufl.sin(1 * np.pi * x[0]) * ufl.sin(1 * np.pi * x[1]),
}


def CR_biharm(mesh: dfx.mesh.Mesh, p: int, uniform_load: bool, bc_type: str) -> dfx.fem.Function:

    Uspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
    Vspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
    MixedSpace = ufl.MixedFunctionSpace(Uspace, Vspace)

    if uniform_load:
        f = dfx.fem.Constant(mesh, 1.0)
        g = dfx.fem.Constant(mesh, 0.0)

    else:
        u_ex = mms_u_ex[bc_type](ufl.SpatialCoordinate(mesh)) * dfx.fem.Constant(mesh, 1.0)
        v_ex = -ufl.div(ufl.grad(u_ex))
        f = -ufl.div(ufl.grad(v_ex))
        g = ufl.dot(ufl.grad(u_ex), ufl.FacetNormal(mesh))

    u, v = ufl.TrialFunctions(MixedSpace)
    du, dv = ufl.TestFunctions(MixedSpace)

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

    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tag)
    ds_clamp = ds(marks["clamp"])
    ds_simpl = ds(marks["simpl"])

    a  = ufl.inner(ufl.grad(u), ufl.grad(dv)) * ufl.dx
    a -= v * dv * ufl.dx
    a += ufl.inner(ufl.grad(v), ufl.grad(du)) * ufl.dx
    a += dfx.fem.Constant(mesh, 0.0) * u * du * ufl.dx

    L  = f * du * ufl.dx
    L += dfx.fem.Constant(mesh, 0.0) * dv * ufl.dx


    if bc_type == "Clamped":
        L += g * dv * ufl.ds

    if bc_type == "PartClamp":
        L += g * dv * ds_clamp


    bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
    bc_dofs_U = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
    u_D = dfx.fem.Function(Uspace)
    v_D = dfx.fem.Function(Vspace)
    u_bc = dfx.fem.dirichletbc(u_D, bc_dofs_U)


    if not uniform_load:
        u_D.interpolate(dfx.fem.Expression(u_ex, Uspace.element.interpolation_points))
        v_D.interpolate(dfx.fem.Expression(v_ex, Vspace.element.interpolation_points))

    bcs = [u_bc]
    if bc_type == "SimplySupported":
        bc_ents_V = bc_ents
        bc_dofs_V = dfx.fem.locate_dofs_topological(Vspace, mesh.topology.dim - 1, bc_ents_V)
        v_bc = dfx.fem.dirichletbc(v_D, bc_dofs_V)
        bcs.append(v_bc)
    if bc_type == "PartClamp":
        bc_not_ents_V = dfx.mesh.locate_entities_boundary(mesh, mesh.topology.dim - 1, part_clamp_marker)
        bc_ents_V = np.setdiff1d(bc_ents, bc_not_ents_V)
        bc_dofs_V = dfx.fem.locate_dofs_topological(Vspace, mesh.topology.dim - 1, bc_ents_V)
        v_bc = dfx.fem.dirichletbc(v_D, bc_dofs_V)
        bcs.append(v_bc)

    petsc_pref = "L_biharm_cr_"
    petsc_opts = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
        "mat_mumps_icntl_14": 140,
    }

    problem = dfpetsc.LinearProblem(ufl.extract_blocks(a), ufl.extract_blocks(L), 
                                    bcs=bcs, petsc_options=petsc_opts, petsc_options_prefix=petsc_pref)

    u_h, v_h = problem.solve()

    return u_h


def DG_biharm(mesh: dfx.mesh.Mesh, p: int, uniform_load: bool, bc_type: str) -> dfx.fem.Function:
    from dg_optpar import get_dg_penalty_parameters_triangle

    Uspace = dfx.fem.functionspace(mesh, ("Lagrange", p))

    if uniform_load:
        f = dfx.fem.Constant(mesh, 1.0)
        g = dfx.fem.Constant(mesh, 0.0)
        l = dfx.fem.Constant(mesh, 0.0)

    else:
        u_ex = mms_u_ex[bc_type](ufl.SpatialCoordinate(mesh)) * dfx.fem.Constant(mesh, 1.0)
        v_ex = -ufl.div(ufl.grad(u_ex))
        f = -ufl.div(ufl.grad(v_ex))
        g = ufl.dot(ufl.grad(u_ex), ufl.FacetNormal(mesh))
        l = v_ex


    a_val = 2.0e0
    sigma, sigma_bound = get_dg_penalty_parameters_triangle(mesh, a_val, p)
    
    h = ufl.FacetArea(mesh)
    n = ufl.FacetNormal(mesh)


    u = ufl.TrialFunction(Uspace)
    du = ufl.TestFunction(Uspace)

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

    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tag)
    ds_clamp = ds(marks["clamp"])
    ds_simpl = ds(marks["simpl"])
    
    a  = ufl.div(ufl.grad(u)) * ufl.div(ufl.grad(du)) * ufl.dx

    a -= ufl.avg(ufl.div(ufl.grad(u))) * ufl.jump(ufl.grad(du), n) * ufl.dS
    a -= ufl.avg(ufl.div(ufl.grad(du))) * ufl.jump(ufl.grad(u), n) * ufl.dS

    a += sigma / h("+") * ufl.jump(ufl.grad(u), n) * ufl.jump(ufl.grad(du), n) * ufl.dS

    L  = f * du * ufl.dx


    if bc_type == "Clamped":
        a += -ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(du), n) * ufl.ds
        a += -ufl.div(ufl.grad(du)) * ufl.dot(ufl.grad(u), n) * ufl.ds
        a += sigma_bound / h * ufl.dot(ufl.grad(u), n) * ufl.dot(ufl.grad(du), n) * ufl.ds

        L += -ufl.div(ufl.grad(du)) * g * ufl.ds
        L += sigma_bound / h * g * ufl.dot(ufl.grad(du), n) * ufl.ds

    if bc_type == "SimplySupported":
        L -= l * ufl.dot(ufl.grad(du), n) * ufl.ds

    if bc_type == "PartClamp":
        a += -ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(du), n) * ds_clamp
        a += -ufl.div(ufl.grad(du)) * ufl.dot(ufl.grad(u), n) * ds_clamp
        a += sigma_bound / h * ufl.dot(ufl.grad(u), n) * ufl.dot(ufl.grad(du), n) * ds_clamp

        L += -ufl.div(ufl.grad(du)) * g * ds_clamp
        L += sigma_bound / h * g * ufl.dot(ufl.grad(du), n) * ds_clamp

        L -= l * ufl.dot(ufl.grad(du), n) * ds_simpl
        

    bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
    bc_dofs_U = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
    u_D = dfx.fem.Function(Uspace)
    u_bc = dfx.fem.dirichletbc(u_D, bc_dofs_U)
    
    if not uniform_load:
        u_D.interpolate(dfx.fem.Expression(u_ex, Uspace.element.interpolation_points))


    bcs = [u_bc]


    petsc_pref = "L_biharm_dg_"
    petsc_opts = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
    }


    problem = dfpetsc.LinearProblem(a, L, bcs=bcs, petsc_options=petsc_opts, petsc_options_prefix=petsc_pref)

    u_h = problem.solve()

    return u_h


def HHJ_biharm(mesh: dfx.mesh.Mesh, p: int, uniform_load: bool, bc_type: str) -> dfx.fem.Function:

    Uspace = dfx.fem.functionspace(mesh, ("CG", p))
    Sigma_el = basix.ufl.element("HHJ", mesh.basix_cell(), p-1, shape=(2, 2))
    Sigmaspace = dfx.fem.functionspace(mesh, Sigma_el)


    if uniform_load:
        f = dfx.fem.Constant(mesh, 1.0)
        g = dfx.fem.Constant(mesh, 0.0)
        l = dfx.fem.Constant(mesh, 0.0)

    else:
        u_ex = mms_u_ex[bc_type](ufl.SpatialCoordinate(mesh)) * dfx.fem.Constant(mesh, 1.0)
        v_ex = -ufl.div(ufl.grad(u_ex))
        f = -ufl.div(ufl.grad(v_ex))
        g = ufl.dot(ufl.grad(u_ex), ufl.FacetNormal(mesh))
        l = v_ex

    # Mesh tags for boundary conditions
    marks = {"clamp": 1, "simpl": 2}

    clamp_ents = dfx.mesh.locate_entities_boundary(mesh, 1, part_clamp_marker)
    simpl_ents = np.setdiff1d(dfx.mesh.exterior_facet_indices(mesh.topology), clamp_ents)

    marked_facets = np.hstack([clamp_ents, simpl_ents])
    marked_values = np.hstack([np.full_like(clamp_ents, marks["clamp"]),
                               np.full_like(simpl_ents, marks["simpl"])])
    sorted_facets = np.argsort(marked_facets)
    facet_tag = dfx.mesh.meshtags(
        mesh, 1, marked_facets[sorted_facets], marked_values[sorted_facets]
    )

    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tag)
    ds_clamp = ds(marks["clamp"])
    ds_simpl = ds(marks["simpl"])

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


    L  = -ufl.inner(f, v) * ufl.dx
    L += ufl.inner(dfx.fem.Constant(mesh, ((0.0, 0.0), (0.0, 0.0))), tau) * ufl.dx  # To ensure tau appears in the rhs
    L += dfx.fem.Constant(mesh, 0.0) * v * ufl.dx  # To ensure v appears in the rhs


    if bc_type == "Clamped":
        # Do not need to remove the boundary integral containing ufl.dot(ufl.grad(u), n) 
        # because the test function component tau_nn is free on the boundary, thus leaving
        # the boundary integral forces homogeneous neumann.
        L -= ufl.dot(ufl.dot(tau, n), n) * g * ufl.ds

    if bc_type == "SimplySupported":
        # Remove boundary integral from b_term because dot(dot(sigma, n), n) == h on boundary.
        a -= ufl.dot(ufl.dot(sigma, n), n) * ufl.dot(ufl.grad(v), n) * ufl.ds
        # Also for test function, since we apply a Dirichlet bc on the normal-normal component of sigma:
        a -= ufl.dot(ufl.dot(tau, n), n) * ufl.dot(ufl.grad(u), n) * ufl.ds

    if bc_type == "PartClamp":
        # Remove boundary integrals on the simply supported portion
        a -= ufl.dot(ufl.dot(sigma, n), n) * ufl.dot(ufl.grad(v), n) * ds_simpl
        a -= ufl.dot(ufl.dot(tau, n), n) * ufl.dot(ufl.grad(u), n) * ds_simpl
        
        # Inhomogeneous Neumann condition via tau on the clamped portion
        L -= ufl.dot(ufl.dot(tau, n), n) * g * ds_clamp


    if bc_type == "SimplySupported" and not uniform_load:
        assert np.isclose(dfx.fem.assemble_scalar(
            dfx.fem.form(l * ufl.ds)
        ), 0.0, atol=1e-12), "HHJ with simply supported conditions has only been tested for homogeneous stress conditions."


    bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
    u_bc_dofs = dfx.fem.locate_dofs_topological(Uspace, 1, bc_ents)
    u_D = dfx.fem.Function(Uspace)
    u_bc = dfx.fem.dirichletbc(u_D, u_bc_dofs)

    S_D = dfx.fem.Function(Sigmaspace)

    if not uniform_load:
        u_D.interpolate(dfx.fem.Expression(u_ex, Uspace.element.interpolation_points))

    bcs = [u_bc]
    
    if bc_type == "SimplySupported":
        S_bc_dofs = dfx.fem.locate_dofs_topological(Sigmaspace, 1, bc_ents)
        S_bc = dfx.fem.dirichletbc(S_D, S_bc_dofs)
        bcs.append(S_bc)
        
    if bc_type == "PartClamp":
        # Apply the Dirichlet BC on Sigma ONLY to the simply supported boundaries
        S_bc_dofs = dfx.fem.locate_dofs_topological(Sigmaspace, 1, simpl_ents)
        S_bc = dfx.fem.dirichletbc(S_D, S_bc_dofs)
        bcs.append(S_bc)


    petsc_pref = "L_biharm_HHJ_"
    petsc_opts = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
    }

    problem = dfpetsc.LinearProblem(ufl.extract_blocks(a), ufl.extract_blocks(L), 
                                bcs=bcs, petsc_options_prefix=petsc_pref, petsc_options=petsc_opts)


    problem.solve()
    sigma_h, u_h = problem.u

    return u_h


def main():
    from mpi4py import MPI
    assert MPI.COMM_WORLD.size == 1, "Only use in serial."

    from pathlib import Path

    import pyvista as pv

    N = 60
    p = 2

    # PART_CLAMP_BOUNDS[1] = 0.5 + 1.0 / N
    PART_CLAMP_BOUNDS[1] = 0.6
    print(f"Using part clamp bounds: {PART_CLAMP_BOUNDS}")

    cell_type = [
        # HHJ only works with triangles
        dfx.mesh.CellType.triangle,
        dfx.mesh.CellType.quadrilateral,
    ][0]

    square_mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=cell_type,
                                            ghost_mode=dfx.mesh.GhostMode.shared_facet)

    L_entities = dfx.mesh.locate_entities(square_mesh, square_mesh.topology.dim, L_func)

    mesh, *_ = dfx.mesh.create_submesh(square_mesh, square_mesh.topology.dim, L_entities)
    mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim - 1)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

    Uspace = dfx.fem.functionspace(mesh, ("CG", p))
    topology, cell_types, geometry = dfx.plot.vtk_mesh(Uspace)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)


    output_figure_dir = Path("output/sapondzyan_figs")
    output_figure_dir.mkdir(parents=True, exist_ok=True)

    policy = dfx.io.VTXMeshPolicy.update
    out_path = "output/sapondzyan.bp"
    uh_write_cr = dfx.fem.Function(Uspace, name="u_cr")
    uh_write_dg = dfx.fem.Function(Uspace, name="u_dg")
    uh_write_hhj = dfx.fem.Function(Uspace, name="u_hhj")
    writer = dfx.io.VTXWriter(MPI.COMM_WORLD, out_path, [uh_write_cr, uh_write_dg, uh_write_hhj], mesh_policy=policy)
    t = 0.0

    solutions = {solver: None for solver in [CR_biharm, DG_biharm, HHJ_biharm]}

    # Define the three points making up your two segments
    # Note: Z-coordinate is set to 0.0
    corner_points = [
        (PART_CLAMP_BOUNDS[0], PART_CLAMP_BOUNDS[1], 0.0),  # Top of the vertical segment
        (PART_CLAMP_BOUNDS[0], PART_CLAMP_BOUNDS[0], 0.0),  # The reentrant corner
        (PART_CLAMP_BOUNDS[1], PART_CLAMP_BOUNDS[0], 0.0)   # Right side of the horizontal segment
    ]

    # Create a continuous line through these points
    highlight_line = pv.MultipleLines(points=corner_points)

    for uniform_load in [True]:#, False]:
        # for bc_type in ["Clamped", "SimplySupported", "PartClamp"]:
        for bc_type in ["PartClamp"]:
            
            # Determine base filename prefixes
            prefix = "ul_" if uniform_load else "mms_"
            if bc_type == "Clamped":
                bc_str = "clamp_"
            elif bc_type == "PartClamp":
                bc_str = "partclamp_"
            else:
                bc_str = "simply_"
                
            # 1. Initialize the multi-plotter for the 3 solvers
            # Adjust window_size as needed to maintain aspect ratios side-by-side
            plotter_multi = pv.Plotter(shape=(1, 3), off_screen=True, window_size=[3000, 1000])

            global_min, global_max = np.inf, -np.inf  # To track global color limits across solvers

            for i, solver in enumerate([CR_biharm, DG_biharm, HHJ_biharm]):
                solver_name = solver.__name__[:-7]
                print(f"solver: {solver_name}, {bc_type = }, {uniform_load = }, {t = }")
                # Solve the PDE for the current solver and store the solution
                u_h = solver(mesh, p, uniform_load, bc_type)
                solutions[solver] = u_h
                global_min = min(global_min, u_h.x.array.min())
                global_max = max(global_max, u_h.x.array.max())

            clim = (global_min, global_max)  # Set consistent color limits for all solvers

            for i, solver in enumerate([CR_biharm, DG_biharm, HHJ_biharm]):
                solver_name = solver.__name__[:-7]

                fig_name = f"{prefix}{bc_str}{solver_name}"
                save_path = output_figure_dir / fig_name

                # Retrieve solution
                u_h = solutions[solver]

                # Update writers
                if solver_name == "CR":
                    uh_write_cr.x.array[:] = u_h.x.array[:]
                elif solver_name == "DG":
                    uh_write_dg.x.array[:] = u_h.x.array[:]
                elif solver_name == "HHJ":
                    uh_write_hhj.x.array[:] = u_h.x.array[:]

                # Update PyVista grid
                grid.point_data["u"] = u_h.x.array
                grid.set_active_scalars("u")

                # --- ORIGINAL LOGIC: Save individual solver figure ---
                plotter_2d = pv.Plotter(off_screen=True)
                plotter_2d.add_mesh(grid, show_edges=False, cmap="viridis", show_scalar_bar=False)
                plotter_2d.view_xy()
                plotter_2d.add_scalar_bar("u", title_font_size=20, label_font_size=16, color="black", fmt="%.2e")
                if bc_type == "PartClamp":
                    # Add the highlight line to visually indicate the part of the boundary that is clamped in the PartClamp case
                    plotter_2d.add_mesh(highlight_line, color="darkorange", line_width=5)
                plotter_2d.set_background("white")
                plotter_2d.save_graphic(save_path.with_suffix(".pdf"))
                plotter_2d.screenshot(save_path.with_suffix(".png"), transparent_background=True, window_size=[2000, 2000])
                plotter_2d.close()

                # --- NEW LOGIC: Add to multi-plotter ---
                plotter_multi.subplot(0, i)
                # CRITICAL: Use grid.copy() so subsequent solvers don't overwrite this subplot's data
                plotter_multi.add_mesh(grid.copy(), clim=clim, show_edges=False, cmap="viridis", show_scalar_bar=False)
                plotter_multi.view_xy()
                
                # Add a title to each subplot to distinguish the solvers
                plotter_multi.add_text(f"{solver_name}", font_size=16, color="black", position="upper_edge")
                if i == 1:
                    plotter_multi.add_scalar_bar("u", title_font_size=20, label_font_size=16, color="black", fmt="%.2e", 
                                                 position_x=0.2)
                
                if bc_type == "PartClamp":
                    # Add the highlight line to visually indicate the part of the boundary that is clamped in the PartClamp case
                    plotter_multi.add_mesh(highlight_line, color="darkorange", line_width=5)

            # --- Save the combined multi-plotter figure ---
            plotter_multi.set_background("white", all_renderers=True)
            multi_fig_name = f"{prefix}{bc_str}comparison"
            multi_save_path = output_figure_dir / multi_fig_name
            
            plotter_multi.save_graphic(multi_save_path.with_suffix(".pdf"))
            plotter_multi.screenshot(multi_save_path.with_suffix(".png"), transparent_background=True)
            plotter_multi.close()

            writer.write(t)
            t += 1.0

    writer.close()

    return

if __name__ == "__main__":
    main()

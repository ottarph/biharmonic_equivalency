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


mms_u_ex = {
    # Chosen so that the corresponding boundary conditions are homogeneous.
    "Clamped": lambda x: ufl.sin(2 * np.pi * x[0])**2 * ufl.sin(2 * np.pi * x[1])**2,
    "SimplySupported": lambda x: ufl.sin(2 * np.pi * x[0]) * ufl.sin(2 * np.pi * x[1])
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

    a  = ufl.inner(ufl.grad(u), ufl.grad(dv)) * ufl.dx
    a -= v * dv * ufl.dx
    a += ufl.inner(ufl.grad(v), ufl.grad(du)) * ufl.dx
    a += dfx.fem.Constant(mesh, 0.0) * u * du * ufl.dx

    L  = f * du * ufl.dx
    L += dfx.fem.Constant(mesh, 0.0) * dv * ufl.dx


    if bc_type == "Clamped":
        L += g * dv * ufl.ds


    bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
    bc_dofs_U = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
    bc_dofs_V = dfx.fem.locate_dofs_topological(Vspace, mesh.topology.dim - 1, bc_ents)
    u_D = dfx.fem.Function(Uspace)
    v_D = dfx.fem.Function(Vspace)
    u_bc = dfx.fem.dirichletbc(u_D, bc_dofs_U)
    v_bc = dfx.fem.dirichletbc(v_D, bc_dofs_V)

    if not uniform_load:
        u_D.interpolate(dfx.fem.Expression(u_ex, Uspace.element.interpolation_points))
        v_D.interpolate(dfx.fem.Expression(v_ex, Vspace.element.interpolation_points))

    bcs = [u_bc]
    if bc_type == "SimplySupported":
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

    Uspace = dfx.fem.functionspace(mesh, ("Lagrange", p))

    if uniform_load:
        f = dfx.fem.Constant(mesh, 1.0)
        g = dfx.fem.Constant(mesh, 0.0)
        h = dfx.fem.Constant(mesh, 0.0)

    else:
        u_ex = mms_u_ex[bc_type](ufl.SpatialCoordinate(mesh)) * dfx.fem.Constant(mesh, 1.0)
        v_ex = -ufl.div(ufl.grad(u_ex))
        f = -ufl.div(ufl.grad(v_ex))
        g = ufl.dot(ufl.grad(u_ex), ufl.FacetNormal(mesh))
        h = v_ex


    alpha = dfx.fem.Constant(mesh, 8.0e+0 * p**2)
    h = ufl.CellDiameter(mesh)
    h_avg = (h("+") + h("-")) / 2.0
    n = ufl.FacetNormal(mesh)


    u = ufl.TrialFunction(Uspace)
    du = ufl.TestFunction(Uspace)


    
    a  = ufl.div(ufl.grad(u)) * ufl.div(ufl.grad(du)) * ufl.dx
    a += alpha / h_avg * ufl.jump(ufl.grad(u), n) * ufl.jump(ufl.grad(du), n) * ufl.dS
    a -= ufl.avg(ufl.div(ufl.grad(u))) * ufl.jump(ufl.grad(du), n) * ufl.dS
    a -= ufl.avg(ufl.div(ufl.grad(du))) * ufl.jump(ufl.grad(u), n) * ufl.dS

    L  = f * du * ufl.dx


    if bc_type == "Clamped":
        a += -ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(du), n) * ufl.ds
        a += -ufl.div(ufl.grad(du)) * ufl.dot(ufl.grad(u), n) * ufl.ds
        a += alpha / h * ufl.dot(ufl.grad(u), n) * ufl.dot(ufl.grad(du), n) * ufl.ds

        L += -ufl.div(ufl.grad(du)) * g * ufl.ds
        L += alpha / h * g * ufl.dot(ufl.grad(du), n) * ufl.ds

    if bc_type == "SimplySupported":
        L -= h * ufl.dot(ufl.grad(du), n) * ufl.ds
        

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
        h = dfx.fem.Constant(mesh, 0.0)

    else:
        u_ex = mms_u_ex[bc_type](ufl.SpatialCoordinate(mesh)) * dfx.fem.Constant(mesh, 1.0)
        v_ex = -ufl.div(ufl.grad(u_ex))
        f = -ufl.div(ufl.grad(v_ex))
        g = ufl.dot(ufl.grad(u_ex), ufl.FacetNormal(mesh))
        h = v_ex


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

        # a -=         ufl.dot(ufl.dot(tau, n), n) * ufl.dot(ufl.grad(u), n) * ufl.ds
        
        L -= ufl.dot(ufl.dot(tau, n), n) * g * ufl.ds

    if bc_type == "SimplySupported":
        # Remove boundary integral from b_term because dot(dot(sigma, n), n) == h on boundary.
        a -= ufl.dot(ufl.dot(sigma, n), n) * ufl.dot(ufl.grad(v), n) * ufl.ds
        # Also for test function, since we apply a Dirichlet bc on the normal-normal component of sigma:
        a -= ufl.dot(ufl.dot(tau, n), n) * ufl.dot(ufl.grad(u), n) * ufl.ds


    if bc_type == "SimplySupported" and not uniform_load:
        assert np.isclose(dfx.fem.assemble_scalar(
            dfx.fem.form(h * ufl.ds)
        ), 0.0, atol=1e-12), "HHJ with simply supported conditions has only been tested for homogeneous stress conditions."


    bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
    u_bc_dofs = dfx.fem.locate_dofs_topological(Uspace, 1, bc_ents)
    u_D = dfx.fem.Function(Uspace)
    u_bc = dfx.fem.dirichletbc(u_D, u_bc_dofs)

    S_bc_dofs = dfx.fem.locate_dofs_topological(Sigmaspace, 1, bc_ents)
    S_D = dfx.fem.Function(Sigmaspace)
    S_bc = dfx.fem.dirichletbc(S_D, S_bc_dofs)

    if not uniform_load:
        u_D.interpolate(dfx.fem.Expression(u_ex, Uspace.element.interpolation_points))

    bcs = [u_bc]
    if bc_type == "SimplySupported":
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

    N = 40
    p = 3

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

    for solver in [CR_biharm, DG_biharm, HHJ_biharm]:
        for bc_type in ["Clamped", "SimplySupported"]:
            for uniform_load in [True, False]:
                solver_name = solver.__name__[:-7]
                print(f"solver: {solver_name}, {bc_type = }, {uniform_load = }")

                if uniform_load:
                    fig_name = "ul_"
                else:
                    fig_name = "mms_"
                if bc_type == "Clamped":
                    fig_name += "clamp_"
                else:
                    fig_name += "simply_"
                fig_name += f"{solver_name}"
                save_path = output_figure_dir / fig_name


                u_h = solver(mesh, p, uniform_load, bc_type)


                grid.point_data["u"] = u_h.x.array
                grid.set_active_scalars("u")

                plotter_2d = pv.Plotter(off_screen=True)

                plotter_2d.add_mesh(grid, show_edges=False, cmap="viridis",
                                    show_scalar_bar=False)
                plotter_2d.view_xy()

                plotter_2d.add_scalar_bar("u", 
                                        title_font_size=20, 
                                        label_font_size=16, 
                                        color="black",
                                        fmt="%.2e")

                plotter_2d.set_background("white")

                plotter_2d.save_graphic(save_path.with_suffix(".pdf"))


                plotter_2d.screenshot(save_path.with_suffix(".png"), 
                                    transparent_background=True, 
                                    window_size=[2000, 2000])

                plotter_2d.close()




    return

if __name__ == "__main__":
    main()

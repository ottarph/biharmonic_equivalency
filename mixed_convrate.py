import numpy as np
import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import ufl

from mpi4py import MPI
import matplotlib.pyplot as plt

errors = []

for N in [10, 20, 40, 80]:
    square_mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=dfx.mesh.CellType.quadrilateral)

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

    BC_type = "Clamped"
    BC_type = "SimplySupported"

    p = 2
    Uspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
    Vspace = dfx.fem.functionspace(mesh, ("Lagrange", p))
    MixedSpace = ufl.MixedFunctionSpace(Uspace, Vspace)


    x = ufl.SpatialCoordinate(mesh)
    u_exact = ufl.sin(2 * np.pi * x[0]) * ufl.sin(2 * np.pi * x[1])
    v_exact = -ufl.div(ufl.grad(u_exact))
    f = -ufl.div(ufl.grad(v_exact))

    u, v = ufl.TrialFunctions(MixedSpace)
    du, dv = ufl.TestFunctions(MixedSpace)


    a  = ufl.inner(ufl.grad(u), ufl.grad(dv)) * ufl.dx
    a -= v * dv * ufl.dx
    a += ufl.inner(ufl.grad(v), ufl.grad(du)) * ufl.dx
    a += dfx.fem.Constant(mesh, 0.0) * u * du * ufl.dx

    L  = dfx.fem.Constant(mesh, 0.0) * du * ufl.dx
    L += dfx.fem.Constant(mesh, 0.0) * dv * ufl.dx
    L += f * du * ufl.dx




    bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
    bc_dofs_U = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
    bc_dofs_V = dfx.fem.locate_dofs_topological(Vspace, mesh.topology.dim - 1, bc_ents)
    u_D = dfx.fem.Function(Uspace)
    v_D = dfx.fem.Function(Vspace)
    u_D.interpolate(dfx.fem.Expression(u_exact, Uspace.element.interpolation_points))
    v_D.interpolate(dfx.fem.Expression(u_exact, Vspace.element.interpolation_points))
    u_bc = dfx.fem.dirichletbc(u_D, bc_dofs_U)
    v_bc = dfx.fem.dirichletbc(v_D, bc_dofs_V)




    petsc_pref = "L_biharm_"
    petsc_opts = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
        "mat_mumps_icntl_14": 200,
    }

    bcs_clamped = [u_bc]
    bcs_simply_supported = [u_bc, v_bc]


    a_block = ufl.extract_blocks(a)
    L_block = ufl.extract_blocks(L)
    problem_clamped = dfpetsc.LinearProblem(a_block, L_block, bcs=bcs_clamped, petsc_options=petsc_opts, petsc_options_prefix=petsc_pref)
    problem_simply_supported = dfpetsc.LinearProblem(a_block, L_block, bcs=bcs_simply_supported, petsc_options=petsc_opts, petsc_options_prefix=petsc_pref)


    uh_c, vh_c = problem_clamped.solve()
    uh_c.name = "u_c"
    vh_c.name = "v_c"

    uh_s, vh_s = problem_simply_supported.solve()
    uh_s.name = "u_s"
    vh_s.name = "v_s"



    L2_error = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form((uh_s - u_exact)**2 * ufl.dx)))
    print(f"L2 error: {L2_error:.2e}")

    H1_error_c = np.sqrt(dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(ufl.grad(uh_s - u_exact), ufl.grad(uh_s - u_exact)) * ufl.dx)))
    print(f"H1 error          clamped: {H1_error_c:.2e}")
    # print(f"H1 error simply supported: {H1_error_s:.2e}")

    errors.append((N, L2_error, H1_error_c))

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
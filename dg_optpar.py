import dolfinx as dfx
import ufl
import basix
import numpy as np

def get_dg_penalty_parameters(mesh: dfx.mesh.Mesh, a_val: float, p: int):
    """
    Local parameter selection proposed in 
    *Local parameter selection in the C^0 interior penalty method for the biharmonic equation*
    by Bringmann, Carstensen, and Streitberger, 2023.
    """
    if mesh.basix_cell() == basix.CellType.quadrilateral:
        return get_dg_penalty_parameters_quadrilateral(mesh, a_val, p)
        raise ValueError("The local parameter selection is only defined for simplicial meshes for now. Extension to quadrilateral meshes in paper.")
    
    h = ufl.FacetArea(mesh)
    vol = ufl.CellVolume(mesh)

    alpha_base = dfx.fem.Constant(mesh, a_val)
    
    # Note that h("+") == h("-"), since h is the facet area, not cell volume.
    sigma = 3.0 * alpha_base * p * (p - 1) / 8.0 * h("+")**2 * 2 * ufl.avg(1 / vol)
    sigma_boundary = 3.0 * alpha_base * p * (p - 1) * h**2 / 2 * (1 / vol)

    return sigma, sigma_boundary

def get_dg_penalty_parameters_quadrilateral(mesh: dfx.mesh.Mesh, a_val: float, p: int):
    """
    Local parameter selection proposed in 
    *Local parameter selection in the C^0 interior penalty method for the biharmonic equation*
    by Bringmann, Carstensen, and Streitberger, 2023.
    """
    assert mesh.basix_cell() == basix.CellType.quadrilateral

    raise NotImplementedError("Not ready because ufl.FacetArea does not work for quadrilateral cells.")
    
    h = ufl.FacetArea(mesh)
    vol = dfx.fem.Function(dfx.fem.functionspace(mesh, ("DG", 0)), name="cell_volume")
    vol.x.array[:] = compute_quadrilateral_cell_volumes(mesh)
    alpha_base = dfx.fem.Constant(mesh, a_val)
    
    # breakpoint()
    # Note that h("+") == h("-"), since h is the facet area, not cell volume.
    sigma = alpha_base * (p - 1)**2 * h("+")**2 * 2 * ufl.avg(1 / vol)
    sigma_boundary = 4.0 * alpha_base * (p - 1)**2 * h**2 * (1 / vol)

    return sigma, sigma_boundary


def compute_quadrilateral_cell_volumes(mesh: dfx.mesh.Mesh):

    edge_1 = np.array([0, 2])
    edge_2 = np.array([0, 1])

    edge_3 = np.array([3, 1])
    edge_4 = np.array([3, 2])

    edges_1 = mesh.geometry.dofmap[:, edge_1]
    edges_2 = mesh.geometry.dofmap[:, edge_2]
    edges_3 = mesh.geometry.dofmap[:, edge_3]
    edges_4 = mesh.geometry.dofmap[:, edge_4]

    edges_1_vec = mesh.geometry.x[edges_1[:, 1]] - mesh.geometry.x[edges_1[:, 0]]
    edges_2_vec = mesh.geometry.x[edges_2[:, 1]] - mesh.geometry.x[edges_2[:, 0]]
    edges_3_vec = mesh.geometry.x[edges_3[:, 1]] - mesh.geometry.x[edges_3[:, 0]]
    edges_4_vec = mesh.geometry.x[edges_4[:, 1]] - mesh.geometry.x[edges_4[:, 0]]

    areas_12 = 0.5 * (edges_1_vec[:, 0] * edges_2_vec[:, 1] - edges_1_vec[:, 1] * edges_2_vec[:, 0])
    areas_34 = 0.5 * (edges_3_vec[:, 0] * edges_4_vec[:, 1] - edges_3_vec[:, 1] * edges_4_vec[:, 0])

    return areas_12 + areas_34


def main():

    import mpi4py.MPI as MPI
    import matplotlib.pyplot as plt

    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    N = 16
    mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=dfx.mesh.CellType.quadrilateral)
    mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim - 1)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

    x0 = mesh.geometry.x * 1.0

    mesh.geometry.x[:, 0] += 0.03 * np.sin(2 * np.pi * x0[:, 1]) + 0.3 * x0[:,1]
    mesh.geometry.x[:, 1] += 0.03 * np.sin(1 * np.pi * x0[:, 0])

    LIMS = [-0.1, 1.5, -0.1, 1.3]


    cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells_local = cell_map.size_local + cell_map.num_ghosts

    print(f"r{mesh.comm.rank}: {num_cells_local = }")

    cycle = np.array([0, 1, 3, 2, 0])

    DG0 = dfx.fem.functionspace(mesh, ("DG", 0))
    vol = dfx.fem.Function(DG0, name="cell_volume")

    vol.x.array[:] = compute_quadrilateral_cell_volumes(mesh)
    
    # 1. Extract volumes and set up the colormap / normalizer
    volumes = vol.x.array[:]
    # Normalize maps your min and max volume to a 0.0 - 1.0 scale
    norm = mcolors.Normalize(vmin=volumes.min(), vmax=volumes.max())
    cmap = cm.viridis  # You can change this to 'plasma', 'inferno', 'coolwarm', etc.

    plt.figure()
    for c in range(num_cells_local):
        cell_vertices = mesh.geometry.dofmap[c,:]
        cell_coords = mesh.geometry.x[cell_vertices]
        
        # 2. Get the specific color for this cell's volume
        cell_color = cmap(norm(volumes[c]))
        
        # Plot the cell edges
        plt.plot(cell_coords[cycle,0], cell_coords[cycle,1], "k-")
        
        # 3. Use plt.fill to color the polygon interior
        plt.fill(cell_coords[cycle,0], cell_coords[cycle,1], color=cell_color, alpha=0.8)

    # 4. (Optional) Add a colorbar so you know what the colors mean
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([]) # Required for older matplotlib versions
    plt.colorbar(sm, ax=plt.gca(), label="Cell Volume")

    plt.xlim(*LIMS[:2])
    plt.ylim(*LIMS[2:])
    sname = f"figures/cellfigs/bcells_r{mesh.comm.rank}.png" if mesh.comm.size > 1 else "figures/cellfigs/bcells.png"
    plt.savefig(sname, dpi=300)
    return


if __name__ == "__main__":
    main()


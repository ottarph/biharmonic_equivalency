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

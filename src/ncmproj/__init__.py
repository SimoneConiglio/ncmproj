"""ncmproj: tying non-matching finite element meshes.

Reproduces Coniglio, Gogu & Morlier, "Weighted Average Continuity Approach and
Moment Correction: new strategies for non-consistent mesh projection in
structural mechanics", Arch. Comput. Methods Eng. (2018),
doi:10.1007/s11831-018-9285-0.
"""
from .interface import Surface
from .operators import expand, rbf, esf, wrm, mortar_mass, waca, internodes_q, wendland
from .moment_correction import (moment_correction, moment_balance_residual,
                                kinematic_correction, reproduction_error)
from .coupling import Subdomain, solve_tied, interface_residual
from . import fem, metrics

__all__ = ["Surface", "expand", "rbf", "esf", "wrm", "mortar_mass", "waca",
           "internodes_q", "wendland", "moment_correction", "moment_balance_residual", "kinematic_correction", "reproduction_error",
           "Subdomain", "solve_tied", "interface_residual", "fem", "metrics"]
__version__ = "0.3.0"

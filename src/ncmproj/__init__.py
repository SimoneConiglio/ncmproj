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

# --- object-oriented / high-level API -------------------------------------
from .mesh import InterfaceMesh, ElementBlock, element_type
from .strategies import make_strategy, available as available_strategies
from .corrections import make_correction, KinematicCorrection, StaticCorrection, Pipeline
from .interface_operator import InterfaceOperator, MPCEquation
from .api import connect, surface, line, nodes, volume
from .io.nastran import read_deck, write_mpc, write_rbe3, replace_bconect, replace_tie, BulkModel, ConversionResult
from . import backend

__all__ = ["Surface", "expand", "rbf", "esf", "wrm", "mortar_mass", "waca",
           "internodes_q", "wendland", "moment_correction", "moment_balance_residual", "kinematic_correction", "reproduction_error",
           "Subdomain", "solve_tied", "interface_residual", "fem", "metrics",
           "InterfaceMesh", "ElementBlock", "element_type", "make_strategy", "available_strategies",
           "make_correction", "KinematicCorrection", "StaticCorrection", "Pipeline", "InterfaceOperator",
           "MPCEquation", "connect", "surface", "line", "nodes", "volume", "read_deck", "write_mpc",
           "write_rbe3", "replace_bconect", "replace_tie", "BulkModel", "ConversionResult", "backend"]
__version__ = "0.4.0"

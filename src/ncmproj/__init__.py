"""ncmproj: tying non-matching finite element meshes.

Reproduces Coniglio, Gogu & Morlier, "Weighted Average Continuity Approach and
Moment Correction: new strategies for non-consistent mesh projection in
structural mechanics", Arch. Comput. Methods Eng. (2018),
doi:10.1007/s11831-018-9285-0.

Public API: :func:`connect` and the mesh constructors (:mod:`ncmproj.api`),
strategies, corrections, :class:`InterfaceOperator`, the deck reader / writer
(:mod:`ncmproj.io`) and the shared numerical kernels (:mod:`ncmproj.kernels`).
The paper reproduction lives in :mod:`ncmproj.paper`; its functions are also
exported here for compatibility with versions <= 0.3.
"""
# --- object-oriented / high-level API -------------------------------------
from .mesh import InterfaceMesh, ElementBlock, element_type
from .strategies import make_strategy, available as available_strategies
from .corrections import make_correction, KinematicCorrection, StaticCorrection, Pipeline
from .interface_operator import InterfaceOperator, MPCEquation
from .api import connect, surface, line, nodes, volume
from .internodes import InternodesOperator, internodes
from .io import read_deck, write_mpc, write_rbe3, replace_bconect, replace_tie, BulkModel, ConversionResult
from . import backend, diagnostics, kernels, paper
from .diagnostics import Diagnostic, inspect

# --- paper reproduction (versions <= 0.3 API) ------------------------------
from .paper import (Surface, expand, rbf, esf, wrm, mortar_mass, waca, internodes_q, wendland,
                    moment_correction, moment_balance_residual, kinematic_correction, reproduction_error,
                    Subdomain, solve_tied, interface_residual, fem, metrics)

__all__ = ["Diagnostic", "inspect", "diagnostics", "Surface", "expand", "rbf", "esf", "wrm", "mortar_mass", "waca",
           "internodes_q", "wendland", "moment_correction", "moment_balance_residual", "kinematic_correction", "reproduction_error",
           "Subdomain", "solve_tied", "interface_residual", "fem", "metrics",
           "InterfaceMesh", "ElementBlock", "element_type", "make_strategy", "available_strategies",
           "make_correction", "KinematicCorrection", "StaticCorrection", "Pipeline", "InterfaceOperator",
           "MPCEquation", "InternodesOperator", "internodes", "connect", "surface", "line", "nodes", "volume", "read_deck", "write_mpc",
           "write_rbe3", "replace_bconect", "replace_tie", "BulkModel", "ConversionResult", "backend",
           "kernels", "paper"]
__version__ = "0.6.4"

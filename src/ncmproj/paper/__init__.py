"""Reproduction of Coniglio, Gogu & Morlier (2018) and the studies built on it.

Functional reference implementations on quad4 interface surfaces
(:class:`~ncmproj.paper.interface.Surface`), the hex8 finite element model of
the benchmarks, the error measures of the paper and the benchmark drivers:

operators          RBF / RL-RBF, ESF, WRM / Mortar, lumped mortar, Internodes, WACA
moment_correction  a priori moment correction (eq. 70-77) and its affine extension
patch_correction   two-sided (rows + columns) corrections, constrained mortar
local_correction   their sparse, pattern-restricted versions
interface, fem, coupling, metrics, dynamics
benchmark, dynamic_benchmark   ``python -m ncmproj.paper.benchmark --config 1``

The object-oriented API (:mod:`ncmproj.api`, strategies, corrections) does
not depend on this package; it shares the numerical kernels of
:mod:`ncmproj.kernels`. The paper operators are kept as the reference the
strategies are tested against (``test_strategies_match_legacy_functions``).
"""
from .operators import expand, rbf, esf, wrm, mortar_mass, waca, internodes_q, wendland
from .moment_correction import (moment_correction, moment_balance_residual, kinematic_correction,
                                reproduction_error)
from .coupling import Subdomain, solve_tied, interface_residual
from .interface import Surface
from . import fem, metrics

__all__ = ["expand", "rbf", "esf", "wrm", "mortar_mass", "waca", "internodes_q", "wendland",
           "moment_correction", "moment_balance_residual", "kinematic_correction", "reproduction_error",
           "Subdomain", "solve_tied", "interface_residual", "Surface", "fem", "metrics"]

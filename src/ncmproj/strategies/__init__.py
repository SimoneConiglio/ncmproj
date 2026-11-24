"""Interpolation strategies (Strategy pattern) and their registry (Factory).

A strategy maps a *slave* and a *master* :class:`~ncmproj.mesh.InterfaceMesh`
to the node-level interpolation operator ``P`` (n_slave x n_master) such that
``u_slave = P u_master`` (per displacement component).

>>> from ncmproj.strategies import make_strategy
>>> make_strategy("waca")                 # WACA on its default base (RL-RBF)
>>> make_strategy({"name": "waca", "base": "mortar"})
>>> make_strategy("rbf", radius_factor=4)

New strategies register themselves with :func:`register`.
"""
from .base import InterpolationStrategy, register, make_strategy, available
from .projection import ProjectionStrategy
from .rbf import RBFStrategy
from .mortar import MortarStrategy, LumpedMortarStrategy
from .waca import WACAStrategy

__all__ = ["InterpolationStrategy", "register", "make_strategy", "available", "ProjectionStrategy",
           "RBFStrategy", "MortarStrategy", "LumpedMortarStrategy", "WACAStrategy"]

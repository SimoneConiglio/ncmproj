"""Strategy base class, registry and factory."""
from __future__ import annotations

from abc import ABC, abstractmethod

_REGISTRY: dict = {}


def register(*names):
    """Class decorator: register a strategy under one or more names."""
    def deco(cls):
        for n in names:
            _REGISTRY[n.lower()] = cls
        cls.names = names
        return cls
    return deco


def available():
    """Registered strategy names."""
    return sorted(_REGISTRY)


def make_strategy(spec="waca", **kwargs) -> "InterpolationStrategy":
    """Factory. ``spec`` is a registered name, a dict ``{"name": ..., **options}``
    or an :class:`InterpolationStrategy` instance (returned unchanged)."""
    if isinstance(spec, InterpolationStrategy):
        return spec
    if isinstance(spec, dict):
        spec = dict(spec); name = spec.pop("name"); kwargs = {**spec, **kwargs}
    else:
        name = spec
    try:
        cls = _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; available: {available()}") from None
    return cls(**kwargs)


class InterpolationStrategy(ABC):
    """Builds the node-level operator P (n_slave x n_master)."""

    #: topological dimensions (slave, master) supported; None = any
    supports = None

    @abstractmethod
    def build(self, slave, master):
        """Return P as a dense array or scipy sparse matrix."""

    def freeze(self, slave, master):
        """Return a copy whose geometry-dependent parameters (e.g. RBF radius)
        are fixed, so that rebuilds and derivatives describe one function."""
        from copy import deepcopy
        return deepcopy(self)

    def check(self, slave, master):
        if self.supports and (slave.dim, master.dim) not in self.supports:
            raise ValueError(f"{type(self).__name__} does not support a {slave.dim}D slave on a "
                             f"{master.dim}D master (supported: {self.supports})")

    def __repr__(self):
        opts = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({opts})"

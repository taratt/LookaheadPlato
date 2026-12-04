"""Lookahead PLATO planar-quadrotor benchmark.

The six-state equations and sampling-MPPI structure are adapted from the
MIT-licensed JAX MPPI-CBF playground at commit e273ec3b8a87dc0746eca260a11db475e8e00f72.
"""

from .physics import QuadrotorParams

__all__ = ["QuadrotorParams"]

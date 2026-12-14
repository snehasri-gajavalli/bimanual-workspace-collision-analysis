"""Base mounting configurations for the two arms.

World frame: origin at the midpoint between the two bases, on the floor/table
plane, +x pointing forward, +z up. The left arm sits at ``y = +separation/2`` and
the right arm at ``y = -separation/2``. A positive *toe-in* angle yaws each base
towards the other arm (left: ``-toe_in``, right: ``+toe_in`` about +z).

The experiment grid is 4 base separations x 3 toe-in angles = 12 configurations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transforms import make_T, rotz

SEPARATIONS_M = (0.4, 0.6, 0.8, 1.0)
TOE_IN_DEG = (0.0, 15.0, 30.0)
BASELINE_SEPARATION_M = 0.6
BASELINE_TOE_IN_DEG = 0.0


@dataclass(frozen=True)
class Mounting:
    separation: float  # distance between base origins [m]
    toe_in_deg: float  # yaw of each base towards the centre line [deg]

    @property
    def name(self) -> str:
        return f"sep{self.separation:.2f}_toe{self.toe_in_deg:02.0f}"

    @property
    def T_w_left(self) -> np.ndarray:
        return make_T(rotz(-np.deg2rad(self.toe_in_deg)), [0.0, +self.separation / 2.0, 0.0])

    @property
    def T_w_right(self) -> np.ndarray:
        return make_T(rotz(+np.deg2rad(self.toe_in_deg)), [0.0, -self.separation / 2.0, 0.0])

    @property
    def is_baseline(self) -> bool:
        return self.separation == BASELINE_SEPARATION_M and self.toe_in_deg == BASELINE_TOE_IN_DEG


def all_mountings() -> list[Mounting]:
    """The 12 evaluated configurations (baseline included)."""
    return [Mounting(s, t) for s in SEPARATIONS_M for t in TOE_IN_DEG]


def baseline() -> Mounting:
    return Mounting(BASELINE_SEPARATION_M, BASELINE_TOE_IN_DEG)

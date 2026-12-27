"""Commanded motions: position, velocity and acceleration as functions of time."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class MotionProfile:
    """
    A commanded motion of one driven coordinate.

    Attributes:
        position, velocity, acceleration: functions of time. Before t = 0 the
            machine is at rest at ``position(0)``.
        duration: time at which the command stops changing.
    """

    position: Callable[[float], float]
    velocity: Callable[[float], float]
    acceleration: Callable[[float], float]
    duration: float


def trapezoidal_move(
    distance: float, max_speed: float, max_acceleration: float, start: float = 0.0
) -> MotionProfile:
    """
    Accelerate, travel at constant speed, and brake: the usual move of a motor drive.

    Short moves that never reach ``max_speed`` become triangular.

    Args:
        distance: signed distance to travel
        max_speed: speed limit (positive)
        max_acceleration: acceleration limit (positive)
        start: position before the move
    """
    if max_speed <= 0 or max_acceleration <= 0:
        raise ValueError("max_speed and max_acceleration must be positive")
    sign, d = (1.0 if distance >= 0 else -1.0), abs(distance)
    ramp = min(max_speed / max_acceleration, float(np.sqrt(d / max_acceleration)))
    peak = max_acceleration * ramp
    cruise = d / peak - ramp if peak > 0 else 0.0
    total = 2 * ramp + cruise

    def acceleration(t: float) -> float:
        if 0 <= t < ramp:
            return sign * max_acceleration
        if total - ramp <= t < total:
            return -sign * max_acceleration
        return 0.0

    def velocity(t: float) -> float:
        if t <= 0 or t >= total:
            return 0.0
        return sign * min(max_acceleration * t, peak, max_acceleration * (total - t))

    def position(t: float) -> float:
        if t <= 0:
            return start
        if t >= total:
            return start + sign * d
        if t < ramp:
            s = 0.5 * max_acceleration * t**2
        elif t < total - ramp:
            s = 0.5 * peak * ramp + peak * (t - ramp)
        else:
            s = d - 0.5 * max_acceleration * (total - t) ** 2
        return start + sign * s

    return MotionProfile(position, velocity, acceleration, total)

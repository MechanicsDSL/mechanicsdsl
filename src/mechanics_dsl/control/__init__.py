"""
MechanicsDSL Control Package

Moving flexible machines without leaving them swinging. ``SwayModel`` finds how a
machine sways when some of its coordinates are driven; ``InputShaper`` turns that
into a command filter, and into C for the controller.
"""

from .motion import MotionProfile, trapezoidal_move
from .shaping import InputShaper, SwayMode
from .sway import SwayModel

__all__ = ["InputShaper", "MotionProfile", "SwayMode", "SwayModel", "trapezoidal_move"]

"""
Input shaping: moving a flexible machine without leaving it swinging.

A command is replaced by a few scaled, delayed copies of itself. The copies are
timed so that the swing each one starts is cancelled by the next. The method needs
no sensor and no feedback, only the frequency and damping of the swing, and it
lengthens every move by a fixed and known time.

References:
    N. C. Singer and W. P. Seering, "Preshaping Command Inputs to Reduce System
    Vibration", ASME J. Dyn. Syst. Meas. Control 112 (1990) 76-82.
"""

import math
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .motion import MotionProfile

# Number of impulses for each kind. Each added impulse costs half a period and
# makes the result less sensitive to an error in the frequency.
_IMPULSES = {"zv": 2, "zvd": 3, "zvdd": 4}


@dataclass(frozen=True)
class SwayMode:
    """
    One way in which a machine swings.

    Attributes:
        frequency: damped frequency, in hertz: what a stopwatch would measure
        damping: damping ratio (0 for none, 1 for critical)
        shape: relative motion of each free coordinate, largest component 1
        share: size of this mode's part in the swing that driving the machine
            causes, relative to the largest mode, between 0 and 1
    """

    frequency: float
    damping: float = 0.0
    shape: Optional[dict] = None
    share: float = 1.0

    def __post_init__(self) -> None:
        if not self.frequency > 0:
            raise ValueError("frequency must be positive")
        if not 0 <= self.damping < 1:
            raise ValueError("damping must be at least 0 and less than 1")


class InputShaper:
    """
    A command filter that cancels the swing of one or more modes.

    Args:
        modes: the modes to cancel. A bare number is read as an undamped frequency
            in hertz.
        kind: "zv" is the shortest (half a period per mode) and tolerates errors of only
            3%;
            "zvd" takes one period and tolerates errors of roughly 14% in the
            frequency; "zvdd" takes a period and a half and tolerates about 24%.

    Example:
        >>> shaper = InputShaper([0.5])
        >>> shaper.duration
        2.0
        >>> [round(a, 2) for a in shaper.amplitudes]
        [0.25, 0.5, 0.25]
    """

    def __init__(self, modes: Sequence, kind: str = "zvd"):
        kind = kind.lower()
        if kind not in _IMPULSES:
            raise ValueError(f"Unknown shaper {kind!r}; choose from {', '.join(_IMPULSES)}")
        self.kind = kind
        self.modes: List[SwayMode] = [
            m if isinstance(m, SwayMode) else SwayMode(float(m)) for m in modes
        ]
        if not self.modes:
            raise ValueError("An input shaper needs at least one mode")

        amplitudes, times = np.array([1.0]), np.array([0.0])
        for mode in self.modes:
            a, t = self._single_mode(mode, _IMPULSES[kind])
            # Shaping for several modes in turn is a convolution of the impulses.
            amplitudes = np.outer(amplitudes, a).ravel()
            times = np.add.outer(times, t).ravel()
        order = np.argsort(times, kind="stable")
        self.amplitudes: np.ndarray = amplitudes[order]
        self.times: np.ndarray = times[order]

    @staticmethod
    def _single_mode(mode: SwayMode, n: int) -> Tuple[np.ndarray, np.ndarray]:
        half_period = 0.5 / mode.frequency
        decay = math.exp(-math.pi * mode.damping / math.sqrt(1 - mode.damping**2))
        a = np.array([math.comb(n - 1, k) * decay**k for k in range(n)])
        return a / a.sum(), half_period * np.arange(n)

    @property
    def duration(self) -> float:
        """Time added to the end of every move, in seconds."""
        return float(self.times[-1])

    def residual(self, frequency: float, damping: float = 0.0) -> float:
        """
        Swing left at the given frequency, as a fraction of the unshaped swing.

        This is the theoretical value for a linear mode: 0 means none is left.
        """
        wd = 2 * math.pi * frequency
        sigma = wd * damping / math.sqrt(1 - damping**2)
        phase = np.exp((sigma + 1j * wd) * (self.times - self.times[-1]))
        return float(abs(np.sum(self.amplitudes * phase)))

    def frequency_band(self, limit: float = 0.05, mode: int = 0) -> Tuple[float, float]:
        """
        Range of true frequencies, in hertz, that leave no more than ``limit`` of the swing.

        Use it to judge how far the model may be wrong before shaping stops working.
        """
        m = self.modes[mode]
        edges = []
        for direction in (-1, 1):
            inside, step = m.frequency, direction * m.frequency * 0.01
            while (
                0.05 < (inside + step) / m.frequency < 3
                and self.residual(inside + step, m.damping) <= limit
            ):
                inside += step
            outside = inside + step
            for _ in range(40):  # bisection
                middle = 0.5 * (inside + outside)
                if self.residual(middle, m.damping) <= limit:
                    inside = middle
                else:
                    outside = middle
            edges.append(inside)
        return edges[0], edges[1]

    def shape(self, command: Callable[[float], float]) -> Callable[[float], float]:
        """The shaped version of a function of time. The command must be at rest before t = 0."""

        def shaped(t: float) -> float:
            return float(sum(a * command(t - ti) for a, ti in zip(self.amplitudes, self.times)))

        return shaped

    def shape_motion(self, motion: MotionProfile) -> MotionProfile:
        """Shape a whole motion: position, velocity and acceleration together."""
        return MotionProfile(
            self.shape(motion.position),
            self.shape(motion.velocity),
            self.shape(motion.acceleration),
            motion.duration + self.duration,
        )

    def taps(self, dt: float) -> List[Tuple[int, float]]:
        """
        The shaper for a controller that runs every ``dt`` seconds: (delay in ticks, weight).

        Impulses that fall between two ticks are split between them in proportion,
        which keeps both the total and the average delay exact.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        out: dict = {}
        for a, t in zip(self.amplitudes, self.times):
            whole = math.floor(t / dt + 1e-9)
            part = max(t / dt - whole, 0.0)
            for delay, weight in ((whole, a * (1 - part)), (whole + 1, a * part)):
                if weight > 1e-12:
                    out[delay] = out.get(delay, 0.0) + float(weight)
        return sorted(out.items())

    def shape_samples(self, samples: Sequence[float], dt: float) -> np.ndarray:
        """Shape a sampled command exactly as the generated C does, sample for sample."""
        x = np.asarray(samples, dtype=float)
        y = np.zeros_like(x)
        for delay, weight in self.taps(dt):
            y += weight * np.concatenate([np.full(min(delay, len(x)), x[0]), x])[: len(x)]
        return y

    def to_c(self, dt: float, name: str = "shaper") -> str:
        """
        C99 for a controller that runs every ``dt`` seconds.

        The code uses single precision, no heap and no maths library, so it runs on
        an Arduino as well as an ARM board. Call ``<name>_init`` once with the
        starting command, then ``<name>_step`` on every tick, and send what it
        returns to the motor. One instance is needed for each motor.
        """
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"{name!r} is not a valid C identifier")
        taps = self.taps(dt)
        size = taps[-1][0] + 1
        up = name.upper()
        modes = "; ".join(f"{m.frequency:.4g} Hz, damping {m.damping:.3g}" for m in self.modes)
        terms = "\n".join(
            f"    y += {float(w):.9g}f * s->history[(s->head + {up}_SIZE - {d}u) % {up}_SIZE];"
            for d, w in taps
        )
        return f"""/* Input shaper ({self.kind.upper()}) generated by MechanicsDSL.
 * Cancels: {modes}.
 * Call every {dt:.6g} s. Adds {self.duration:.4g} s to each move.
 * Memory: {size * 4} bytes for each instance, plus the index.
 */
#ifndef {up}_H
#define {up}_H

#define {up}_SIZE {size}u

typedef struct {{
    float history[{up}_SIZE];
    unsigned int head;
}} {name}_t;

/* Fill the history with the starting command, so that nothing moves at first. */
static inline void {name}_init({name}_t *s, float start) {{
    for (unsigned int i = 0; i < {up}_SIZE; i++) s->history[i] = start;
    s->head = 0;
}}

/* Pass in the command you want; send the returned value to the motor. */
static inline float {name}_step({name}_t *s, float command) {{
    float y = 0.0f;
    s->head = (s->head + 1u) % {up}_SIZE;
    s->history[s->head] = command;
{terms}
    return y;
}}

#endif
"""

    def __repr__(self) -> str:
        f = ", ".join(f"{m.frequency:.4g} Hz" for m in self.modes)
        return f"InputShaper({self.kind}, {f}, adds {self.duration:.3g} s)"

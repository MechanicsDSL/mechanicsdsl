"""How a machine swings when some of its coordinates are driven."""

import copy
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import root

from .motion import MotionProfile
from .shaping import InputShaper, SwayMode


class SwayModel:
    """
    The swing of a compiled system about a resting position.

    Some coordinates are driven: a motor makes them follow a command, whatever the
    load does. The others are free, and swing. The model finds the resting position,
    the frequencies and damping of the swing there, and which modes the drive excites.

    Args:
        compiler: a PhysicsCompiler that has compiled a Lagrangian system. Forces and
            Rayleigh dissipation are taken into account.
        driven: name, or names, of the driven coordinates
        at: position about which to linearise. Values for driven coordinates are used
            as given (default 0); values for free ones are only a first guess, and
            the resting position is solved from there.

    Example:
        >>> model = SwayModel(compiler, driven="x")      # doctest: +SKIP
        >>> model.modes                                  # doctest: +SKIP
        >>> shaper = model.shaper()                      # doctest: +SKIP
        >>> print(shaper.to_c(dt=0.01))                  # doctest: +SKIP
    """

    def __init__(
        self,
        compiler,
        driven: Union[str, Sequence[str]],
        at: Optional[Dict[str, float]] = None,
    ):
        if compiler.lagrangian is None:
            raise ValueError("Compile a system with a \\lagrangian before analysing its sway")
        if compiler.constraints or compiler.non_holonomic_constraints:
            raise ValueError("SwayModel does not support constrained systems yet")
        M, F, coordinates = compiler.mass_matrix_form()
        self.driven: List[str] = [driven] if isinstance(driven, str) else list(driven)
        at = dict(at or {})
        unknown = [q for q in [*self.driven, *at] if q not in coordinates]
        if unknown:
            raise ValueError(
                f"Unknown coordinate {', '.join(unknown)}; this system has {', '.join(coordinates)}"
            )
        self.free: List[str] = [q for q in coordinates if q not in self.driven]
        if not self.driven or not self.free:
            raise ValueError("At least one coordinate must be driven and at least one free")

        values = {name: info["value"] for name, info in compiler.parameters_def.items()}
        by_name = {s.name: s for s in (M.free_symbols | F.free_symbols)}
        params = {by_name[n]: v for n, v in values.items() if n in by_name}
        order = self.driven + self.free
        q = [by_name.get(n, sp.Symbol(n)) for n in order]
        v = [by_name.get(f"{n}_dot", sp.Symbol(f"{n}_dot")) for n in order]
        M, F = M.subs(params), F.subs(params)
        left = (M.free_symbols | F.free_symbols) - set(q) - set(v)
        if left:
            names = ", ".join(sorted(s.name for s in left))
            raise ValueError(f"No value is known for {names}, or the system depends on time")
        rows = [coordinates.index(n) for n in self.free]
        cols = [coordinates.index(n) for n in order]
        M, F = M.extract(rows, cols), F.extract(rows, [0])
        self._nd = len(self.driven)
        self._M = sp.lambdify([q, v], M, "numpy")
        self._F = sp.lambdify([q, v], F, "numpy")
        self._Fq = sp.lambdify([q, v], F.jacobian(q), "numpy")
        self._Fv = sp.lambdify([q, v], F.jacobian(v), "numpy")

        self.equilibrium: Dict[str, float] = self._rest(at)
        self.modes: List[SwayMode] = self._find_modes()

    def at(self, position: Dict[str, float]) -> "SwayModel":
        """
        The same machine about another resting position, without deriving it again.

        Coordinates not named keep their present value as the starting guess. Use this
        to see how the frequencies change over a machine's range of movement.
        """
        unknown = [n for n in position if n not in self.equilibrium]
        if unknown:
            raise ValueError(f"Unknown coordinate {', '.join(unknown)}")
        other = copy.copy(self)
        other.equilibrium = other._rest({**self.equilibrium, **position})
        other.modes = other._find_modes()
        return other

    def _force(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.asarray(self._F(q, v), dtype=float).ravel()

    def _rest(self, at: Dict[str, float]) -> Dict[str, float]:
        qd = np.array([at.get(n, 0.0) for n in self.driven], dtype=float)
        guess = np.array([at.get(n, 0.0) for n in self.free], dtype=float)
        still = np.zeros(self._nd + len(self.free))
        size = np.abs(np.asarray(self._Fq(np.r_[qd, guess], still), dtype=float)).max() or 1.0
        found = root(lambda x: self._force(np.r_[qd, x], still) / size, guess, tol=1e-12)
        if np.abs(self._force(np.r_[qd, found.x], still) / size).max() > 1e-8:
            raise ValueError(
                "No resting position was found near the point given; pass a closer guess in 'at'"
            )
        return dict(zip(self.driven + self.free, np.r_[qd, found.x].tolist()))

    def _find_modes(self) -> List[SwayMode]:
        q = np.array([self.equilibrium[n] for n in self.driven + self.free])
        still, d, n = np.zeros_like(q), self._nd, len(self.free)
        M = np.asarray(self._M(q, still), dtype=float)
        K = -np.asarray(self._Fq(q, still), dtype=float)
        C = -np.asarray(self._Fv(q, still), dtype=float)
        Mff = M[:, d:]
        A = np.block(
            [
                [np.zeros((n, n)), np.eye(n)],
                [-np.linalg.solve(Mff, K[:, d:]), -np.linalg.solve(Mff, C[:, d:])],
            ]
        )
        lam, V = np.linalg.eig(A)
        scale = np.abs(lam).max()
        if lam.real.max() > 1e-6 * scale:
            raise ValueError(
                "The resting position is unstable: the machine would fall away from it, "
                "and input shaping cannot hold it up"
            )
        W = np.linalg.inv(V)
        found = []
        for k in np.where(lam.imag > 1e-6 * scale)[0]:
            s = lam[k]
            # Swing of each free coordinate after a unit step in the drive's acceleration
            push = np.linalg.solve(Mff.astype(complex), M[:, :d] * s**2 + C[:, :d] * s + K[:, :d])
            strength = np.abs(W[k, n:] @ push) / abs(s) ** 3
            found.append((s, V[:n, k], np.abs(V[:n, k]) * strength.max()))
        if not found:
            raise ValueError(
                "The free coordinates do not oscillate, so there is no swing to cancel"
            )
        largest = np.max([f[2] for f in found], axis=0)
        modes = []
        for s, u, swing in sorted(found, key=lambda f: abs(f[0].imag)):
            seen = largest > 1e-12 * largest.max() if largest.max() > 0 else largest > 0
            share = float(np.max(swing[seen] / largest[seen])) if seen.any() else 0.0
            u = (u / u[np.argmax(np.abs(u))]).real
            modes.append(
                SwayMode(
                    frequency=float(s.imag / (2 * np.pi)),
                    damping=float(-s.real / abs(s)) if -s.real > 1e-9 * abs(s) else 0.0,
                    shape=dict(zip(self.free, u.tolist())),
                    share=share,
                )
            )
        return modes

    def shaper(
        self,
        kind: str = "zvd",
        modes: Optional[int] = None,
        min_share: float = 0.05,
        damping: Optional[float] = None,
    ) -> InputShaper:
        """
        Design an input shaper for this machine.

        Args:
            kind: "zv", "zvd" or "zvdd"; see InputShaper
            modes: cancel this many modes, those the drive excites most. By default,
                every mode whose share of the swing is at least ``min_share``.
            min_share: see ``modes``
            damping: use this damping ratio in place of the model's, for example one
                measured on the machine
        """
        ranked = sorted(self.modes, key=lambda m: -m.share)
        if modes is None:
            chosen = [m for m in ranked if m.share >= min_share]
        elif modes < 1:
            raise ValueError("modes must be at least 1")
        else:
            chosen = ranked[:modes]
        if not chosen:
            raise ValueError("Moving the driven coordinates does not make this machine swing")
        if damping is not None:
            chosen = [SwayMode(m.frequency, damping, m.shape, m.share) for m in chosen]
        return InputShaper(sorted(chosen, key=lambda m: m.frequency), kind)

    def simulate(
        self,
        motion: Union[MotionProfile, Dict[str, MotionProfile]],
        t_end: Optional[float] = None,
        dt: float = 0.01,
    ) -> Dict[str, np.ndarray]:
        """
        Drive the full nonlinear model through a motion, starting from rest.

        The motion is relative: a move that starts at 0 starts from the resting position.

        Returns:
            {"t": times, coordinate: values, ...} for driven and free coordinates
        """
        if isinstance(motion, MotionProfile):
            if self._nd != 1:
                raise ValueError("Give one motion for each driven coordinate, by name")
            motion = {self.driven[0]: motion}
        unknown = [name for name in motion if name not in self.driven]
        if unknown:
            raise ValueError(f"{', '.join(unknown)} is not driven")
        rest = np.array([self.equilibrium[n] for n in self.driven + self.free])
        still = MotionProfile(lambda t: 0.0, lambda t: 0.0, lambda t: 0.0, 0.0)
        moves = [motion.get(n, still) for n in self.driven]
        if t_end is None:
            t_end = max(m.duration for m in moves) + 5 / self.modes[0].frequency
        d, n = self._nd, len(self.free)

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            q = np.r_[rest[:d] + [m.position(t) for m in moves], y[:n]]
            v = np.r_[[m.velocity(t) for m in moves], y[n:]]
            a = np.array([m.acceleration(t) for m in moves], dtype=float)
            M = np.asarray(self._M(q, v), dtype=float)
            return np.r_[y[n:], np.linalg.solve(M[:, d:], self._force(q, v) - M[:, :d] @ a)]

        t = np.arange(0, t_end + dt / 2, dt)
        step = 0.02 / max(m.frequency for m in self.modes)
        sol = solve_ivp(
            rhs,
            (0, t[-1]),
            np.r_[rest[d:], np.zeros(n)],
            t_eval=t,
            max_step=step,
            rtol=1e-8,
            atol=1e-10,
        )
        if not sol.success:
            raise RuntimeError(f"The simulation stopped early: {sol.message}")
        out = {"t": t}
        for i, name in enumerate(self.driven):
            out[name] = rest[i] + np.array([moves[i].position(x) for x in t])
        for i, name in enumerate(self.free):
            out[name] = sol.y[i]
        return out

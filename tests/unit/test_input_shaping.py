"""
Tests for mechanics_dsl.control: sway analysis and input shaping.

Reference values come from formulas worked out by hand or from equations written
out here, never from the code under test.
"""

import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from mechanics_dsl import PhysicsCompiler
from mechanics_dsl.control import InputShaper, SwayMode, SwayModel, trapezoidal_move

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "dsl"
G = 9.81


def compiled(source):
    compiler = PhysicsCompiler()
    result = compiler.compile_dsl(source, closed_form=False)
    assert result["success"], result.get("error")
    return compiler


@pytest.fixture(scope="module")
def crane():
    return SwayModel(compiled((EXAMPLES / "gantry_crane.mdsl").read_text()), "x")


@pytest.fixture(scope="module")
def hook():
    return SwayModel(compiled((EXAMPLES / "crane_with_hook.mdsl").read_text()), "x")


def swing_after(model, motion, name):
    out = model.simulate(motion)
    return np.abs(out[name][out["t"] >= motion.duration]).max()


class TestSwayModel:
    def test_crane_frequency_is_that_of_a_pendulum(self, crane):
        # The trolley is driven, so its mass and the load's must not appear.
        assert crane.modes[0].frequency == pytest.approx(math.sqrt(G / 2) / (2 * math.pi), rel=1e-9)
        assert crane.modes[0].damping == 0

    def test_two_modes_of_crane_with_hook(self, hook):
        # det(K - w^2 M) = 0 for the double pendulum, written out by hand
        m1, m2, l1, l2 = 8, 20, 2.0, 0.8
        a = m1 * l1 * l2
        b = -(m1 + m2) * G * (l1 + l2)
        c = (m1 + m2) * G**2
        w2 = np.sort(np.roots([a, b, c]))
        expected = np.sqrt(w2) / (2 * math.pi)
        assert [m.frequency for m in hook.modes] == pytest.approx(expected, rel=1e-9)

    def test_damping_from_rayleigh_dissipation(self):
        source = (EXAMPLES / "gantry_crane.mdsl").read_text()
        source += "\n\\rayleigh{\\frac{1}{2}*30.0*\\dot{theta}^2}"
        mode = SwayModel(compiled(source), "x").modes[0]
        w0, zeta = math.sqrt(G / 2), 30 / (20 * 2**2) / (2 * math.sqrt(G / 2))
        assert mode.damping == pytest.approx(zeta, rel=1e-9)
        assert mode.frequency == pytest.approx(
            w0 * math.sqrt(1 - zeta**2) / (2 * math.pi), rel=1e-9
        )

    def test_resting_position_is_solved(self):
        # Mass on a spring hanging under a driven support: rests m*g/k below it.
        source = r"""\system{hanging}
        \defvar{x}{Position}{m} \defvar{z}{Position}{m}
        \parameter{m}{2.0}{kg} \parameter{k}{50.0}{N/m} \parameter{g}{9.81}{m/s^2}
        \lagrangian{\frac{1}{2}*\dot{x}^2 + \frac{1}{2}*m*\dot{z}^2
                    - \frac{1}{2}*k*(z - x)^2 - m*g*z}
        \initial{x=0, x_dot=0, z=0, z_dot=0}"""
        model = SwayModel(compiled(source), "x", at={"x": 1.0})
        assert model.equilibrium["z"] == pytest.approx(1 - 2 * G / 50, abs=1e-9)
        assert model.modes[0].frequency == pytest.approx(5 / (2 * math.pi), rel=1e-9)

    def test_moving_to_another_position(self, crane):
        assert crane.at({"x": 3.0}).equilibrium == pytest.approx({"x": 3.0, "theta": 0.0})
        assert crane.equilibrium["x"] == 0  # the original is unchanged

    def test_upright_load_is_refused(self, crane):
        with pytest.raises(ValueError, match="unstable"):
            crane.at({"theta": math.pi})

    @pytest.mark.parametrize(
        "driven, at, message",
        [("y", None, "Unknown"), (["x", "theta"], None, "free"), ("x", {"q": 1}, "Unknown")],
    )
    def test_bad_arguments(self, driven, at, message):
        compiler = compiled((EXAMPLES / "gantry_crane.mdsl").read_text())
        with pytest.raises(ValueError, match=message):
            SwayModel(compiler, driven, at)

    def test_simulation_matches_equation_written_by_hand(self, crane):
        # l*theta'' + g*sin(theta) + a(t)*cos(theta) = 0
        move = trapezoidal_move(3, 1.0, 0.8)
        out = crane.simulate(move, t_end=8, dt=0.05)
        ref = solve_ivp(
            lambda t, y: [y[1], -(G * math.sin(y[0]) + move.acceleration(t) * math.cos(y[0])) / 2],
            (0, 8),
            [0, 0],
            t_eval=out["t"],
            max_step=0.005,
            rtol=1e-10,
            atol=1e-12,
        )
        assert np.abs(out["theta"] - ref.y[0]).max() < 2e-6


class TestClosedFormOption:
    def test_same_motion_either_way(self):
        source = (EXAMPLES / "double_pendulum.mdsl").read_text()
        ends = []
        for closed_form in (True, False):
            compiler = PhysicsCompiler()
            assert compiler.compile_dsl(source, closed_form=closed_form)["success"]
            assert ("__mass_matrix__" in compiler.equations) is not closed_form
            ends.append(
                compiler.simulate(t_span=(0, 2), num_points=50, rtol=1e-10, atol=1e-12)["y"]
            )
        assert np.abs(ends[0] - ends[1]).max() < 1e-6

    def test_must_be_a_bool(self):
        with pytest.raises(TypeError):
            PhysicsCompiler().compile_dsl("x", closed_form=1)


class TestShaping:
    def test_shaper_stops_the_swing(self, crane):
        move = trapezoidal_move(3, 1.0, 0.8)
        shaped = crane.shaper().shape_motion(move)
        before, after = swing_after(crane, move, "theta"), swing_after(crane, shaped, "theta")
        assert before > math.radians(3)
        assert after < before / 1000

    def test_shaped_move_ends_in_the_right_place(self, crane):
        shaped = crane.shaper().shape_motion(trapezoidal_move(-2.5, 1.0, 0.8, start=1.0))
        assert shaped.position(0) == pytest.approx(1.0)
        assert shaped.position(shaped.duration) == pytest.approx(-1.5)
        assert shaped.velocity(shaped.duration) == pytest.approx(0)

    def test_both_modes_must_be_shaped(self, hook):
        move = trapezoidal_move(2, 1.0, 1.5)
        one, both = hook.shaper(modes=1), hook.shaper(modes=2)
        left = [swing_after(hook, s.shape_motion(move), "beta") for s in (one, both)]
        assert left[1] < swing_after(hook, move, "beta") / 100
        assert left[1] < left[0] / 5

    def test_tolerates_a_wrong_cable_length(self, crane):
        # Designed for 2 m, used on 2.4 m: 9% low in frequency
        source = (EXAMPLES / "gantry_crane.mdsl").read_text().replace("{l}{2.0}", "{l}{2.4}")
        other = SwayModel(compiled(source), "x")
        move = trapezoidal_move(3, 1.0, 0.8)
        before = swing_after(other, move, "theta")
        assert swing_after(other, crane.shaper("zvd").shape_motion(move), "theta") < 0.05 * before

    @pytest.mark.parametrize("kind", ["zv", "zvd", "zvdd"])
    @pytest.mark.parametrize("damping", [0.0, 0.05, 0.3])
    def test_no_residual_at_design_frequency(self, kind, damping):
        shaper = InputShaper([SwayMode(1.45, damping)], kind)
        assert shaper.amplitudes.sum() == pytest.approx(1)
        assert shaper.amplitudes.min() > 0
        assert shaper.residual(1.45, damping) < 1e-12

    def test_known_zvd_shaper(self):
        shaper = InputShaper([2.0])
        assert shaper.amplitudes == pytest.approx([0.25, 0.5, 0.25])
        assert shaper.times == pytest.approx([0, 0.25, 0.5])

    def test_band_widens_with_each_impulse(self):
        width = []
        for kind in ("zv", "zvd", "zvdd"):
            low, high = InputShaper([1.0], kind).frequency_band()
            width.append(high - low)
        # Published 5% insensitivity: 0.065 for ZV and 0.286 for ZVD
        assert width[0] == pytest.approx(0.065, abs=0.003)
        assert width[1] == pytest.approx(0.286, abs=0.003)
        assert width[2] > width[1]

    def test_measured_damping_overrides_the_model(self, crane):
        assert crane.shaper(damping=0.1).modes[0].damping == 0.1

    @pytest.mark.parametrize(
        "call",
        [
            lambda: InputShaper([]),
            lambda: InputShaper([1.0], "fast"),
            lambda: InputShaper([0.0]),
            lambda: SwayMode(1.0, 1.0),
            lambda: InputShaper([1.0]).taps(0),
            lambda: InputShaper([1.0]).to_c(0.01, "two words"),
            lambda: trapezoidal_move(1, 0, 1),
        ],
    )
    def test_bad_values_are_refused(self, call):
        with pytest.raises(ValueError):
            call()


class TestMove:
    @pytest.mark.parametrize("distance", [3.0, -3.0, 0.2, 0.0])
    def test_velocity_and_position_are_consistent(self, distance):
        move = trapezoidal_move(distance, 1.0, 0.8, start=0.5)
        t = np.linspace(-0.5, move.duration + 0.5, 20001)
        v = np.array([move.velocity(x) for x in t])
        a = np.array([move.acceleration(x) for x in t])
        p = np.array([move.position(x) for x in t])
        dt = t[1] - t[0]
        assert np.abs(0.5 + np.cumsum(v) * dt - p).max() < 1e-3
        assert np.abs(np.cumsum(a) * dt - v).max() < 1e-3
        assert np.abs(v).max() <= 1.0 + 1e-12
        assert p[-1] == pytest.approx(0.5 + distance)


class TestGeneratedCode:
    def test_ticks_keep_total_and_mean_delay(self):
        shaper = InputShaper([SwayMode(1.37, 0.03)])
        taps = shaper.taps(0.01)
        assert sum(w for _, w in taps) == pytest.approx(1)
        mean = sum(d * w for d, w in taps) * 0.01
        assert mean == pytest.approx(float(shaper.amplitudes @ shaper.times))

    @pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
    @pytest.mark.parametrize("dt", [0.01, 0.0037])
    def test_c_agrees_with_python(self, tmp_path, dt):
        shaper = InputShaper([SwayMode(1.45, 0.02), SwayMode(7.9, 0.1)])
        (tmp_path / "arm.h").write_text(shaper.to_c(dt, "arm"))
        (tmp_path / "main.c").write_text(
            '#include <stdio.h>\n#include "arm.h"\n'
            "int main(void) { arm_t s; float x; arm_init(&s, 2.0f);\n"
            'while (scanf("%f", &x) == 1) { printf("%.9g\\n", (double)arm_step(&s, x)); }\n'
            "return 0; }\n"
        )
        flags = "-std=c99 -Wall -Wextra -Wdouble-promotion -Werror -pedantic".split()
        subprocess.run(["gcc", *flags, "main.c", "-o", "run"], cwd=tmp_path, check=True)
        command = np.r_[2.0, 2 + np.cumsum(np.random.default_rng(1).normal(size=2000)) * 0.1]
        done = subprocess.run(
            [str(tmp_path / "run")],
            input="\n".join(repr(float(c)) for c in command),
            capture_output=True,
            text=True,
            check=True,
        )
        got = np.array(done.stdout.split(), dtype=float)
        assert np.abs(got - shaper.shape_samples(command, dt)).max() < 1e-5

    def test_command_line(self, tmp_path):
        out = tmp_path / "crane.h"
        cmd = [
            sys.executable,
            "-m",
            "mechanics_dsl.cli",
            "shape",
            str(EXAMPLES / "gantry_crane.mdsl"),
        ]
        done = subprocess.run(
            [*cmd, "--drive", "x", "-o", str(out)], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        assert "0.3525 Hz" in done.stdout and "shaper_step" in out.read_text()
        bad = subprocess.run([*cmd, "--drive", "nope"], capture_output=True, text=True)
        assert bad.returncode == 1 and "Unknown coordinate" in bad.stderr

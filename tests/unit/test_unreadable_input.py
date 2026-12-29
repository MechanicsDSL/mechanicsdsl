r"""
A specification the compiler cannot read in full must fail, not compile to a
different system. Before 2.2.2 the parser skipped a statement it could not
read, and compile_dsl() reported success for whatever was left.
"""

import numpy as np
import pytest

from mechanics_dsl import PhysicsCompiler

HEAD = r"""
\system{spring}
\defvar{x}{Position}{m}
\parameter{m}{1.0}{kg}
\parameter{k}{4.0}{N/m}
"""
LAGRANGIAN = r"\lagrangian{0.5*m*\dot{x}^2 - 0.5*k*x^2}" + "\n"
INITIAL = r"\initial{x=0.5, x_dot=0.0}" + "\n"


def compile_(source):
    compiler = PhysicsCompiler()
    return compiler, compiler.compile_dsl(source)


@pytest.mark.parametrize(
    "source, expected",
    [
        (HEAD + LAGRANGIAN + r"\initial{x: 0.5}", "'=', not ':'"),
        (HEAD + LAGRANGIAN + r"\initial{xx=0.5}", "xx"),
        (HEAD + LAGRANGIAN + INITIAL + r"\forse{-0.5*\dot{x}}", r"did you mean \force?"),
        (HEAD + LAGRANGIAN + INITIAL + r"\dissipation{0.5*\dot{x}^2}", r"use \rayleigh"),
        (HEAD + LAGRANGIAN + "\\force{-0.5*\\dot{x}\n" + INITIAL, "Expected RBRACE"),
        (HEAD + LAGRANGIAN + r"\force{-0.5*+*\dot{x}}" + INITIAL, "MULTIPLY"),
        (HEAD.replace("{4.0}{N/m}", "{4.0}") + LAGRANGIAN + INITIAL, "Expected LBRACE"),
        (HEAD + LAGRANGIAN.replace("k*x", "kk*x") + INITIAL, "kk"),
        (HEAD + LAGRANGIAN + INITIAL + "stray words", "stray"),
        (HEAD + "\\import{no_such_file.mdsl}\n" + LAGRANGIAN + INITIAL, "no_such_file.mdsl"),
    ],
)
def test_unreadable_input_fails_with_a_reason(source, expected):
    _, result = compile_(source)
    assert result["success"] is False
    assert expected in result["error"]


def test_undefined_symbol_in_a_hamiltonian_fails():
    source = r"""
\system{h}
\defvar{q}{Position}{m}
\parameter{m}{1.0}{kg}
\hamiltonian{p_q^2/(2*m) + 0.5*kk*q^2}
\initial{q=0.5, p_q=0.0}
"""
    _, result = compile_(source)
    assert result["success"] is False
    assert "kk" in result["error"]


def test_every_error_is_listed_once():
    source = HEAD + LAGRANGIAN + r"\initial{x: 0.5}" + "\n\\parameter{c}{}{m}"
    _, result = compile_(source)
    assert "2 statements" in result["error"]
    assert result["error"].count("line ") == 2


def test_target_is_ignored_with_a_warning():
    _, result = compile_(HEAD + LAGRANGIAN + INITIAL + r"\target{cpp}")
    assert result["success"], result.get("error")
    assert any(r"\target" in w for w in result["warnings"])


@pytest.mark.parametrize("unit, stored", [("N.s/m", "((N * s) / m)"), ("", "1")])
def test_units_with_a_dot_or_left_empty_keep_the_constant(unit, stored):
    compiler, result = compile_(
        HEAD + r"\parameter{b}{0.5}{%s}" % unit + LAGRANGIAN + r"\force{-b*\dot{x}}" + INITIAL
    )
    assert result["success"], result.get("error")
    assert compiler.parameters_def["b"] == {"value": 0.5, "unit": stored}


def test_import_reads_a_file_with_an_extension(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "constants.mdsl").write_text("\\parameter{k}{4.0}{N/m}\n")
    source = HEAD.replace("\\parameter{k}{4.0}{N/m}", "\\import{constants.mdsl}")
    compiler, result = compile_(source + LAGRANGIAN + INITIAL)
    assert result["success"], result.get("error")
    solution = compiler.simulate(t_span=(0, 1), num_points=11)
    assert solution["y"][0][-1] == pytest.approx(0.5 * np.cos(2.0), abs=1e-4)


def test_an_unreadable_import_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bad.mdsl").write_text("\\parameter{c}{}{m}\n")
    _, result = compile_(HEAD + "\\import{bad.mdsl}\n" + LAGRANGIAN + INITIAL)
    assert result["success"] is False
    assert "bad.mdsl" in result["error"]


def test_every_region_of_a_boundary_is_kept():
    r"""Only the first \region after a \boundary was read, so a tank had one wall."""
    source = r"""
\system{tank}
\parameter{h}{0.1}{m}
\parameter{g}{9.81}{m/s^2}
\fluid{water}
\region{rectangle}{x=0.0 .. 0.4, y=0.0 .. 0.4}
\particle_mass{0.02}
\equation_of_state{tait}
\boundary{walls}
\region{line}{x=-0.05, y=0.0 .. 1.0}
\region{line}{x=1.0, y=0.0 .. 1.0}
"""
    compiler, result = compile_(source)
    assert result["success"], result.get("error")
    xs = {round(p["x"], 3) for p in compiler.boundary_particles}
    assert {-0.05, 1.0} <= xs


def test_fluid_code_can_be_generated(tmp_path):
    """The generator refused a fluid because it has no coordinates."""
    source = r"""
\system{drop}
\parameter{h}{0.1}{m}
\parameter{g}{9.81}{m/s^2}
\fluid{water}
\region{rectangle}{x=0.0 .. 0.4, y=0.0 .. 0.4}
\particle_mass{0.02}
\equation_of_state{tait}
"""
    compiler, result = compile_(source)
    assert result["success"], result.get("error")
    out = tmp_path / "drop.cpp"
    compiler.compile_to_cpp(str(out), target="standard", compile_binary=False)
    assert out.stat().st_size > 0


def test_unknown_region_shape_fails():
    source = r"""
\system{drop}
\parameter{h}{0.1}{m}
\fluid{water}
\region{triangle}{x=0.0 .. 0.4, y=0.0 .. 0.4}
"""
    _, result = compile_(source)
    assert result["success"] is False
    assert "triangle" in result["error"]


def test_simulating_after_a_failed_compile_fails():
    """It reported success with empty arrays."""
    compiler, _ = compile_(HEAD + LAGRANGIAN + r"\initial{x: 0.5}")
    solution = compiler.simulate(t_span=(0, 1), num_points=11)
    assert solution["success"] is False
    assert "'=', not ':'" in solution["error"]

    # The same compiler works again once it is given something valid.
    assert compiler.compile_dsl(HEAD + LAGRANGIAN + INITIAL)["success"]
    assert compiler.simulate(t_span=(0, 1), num_points=11)["success"]

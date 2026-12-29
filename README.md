![MechanicsDSL Logo](https://raw.githubusercontent.com/MechanicsDSL/mechanicsdsl/main/docs/images/logo.png)

# MechanicsDSL

[![PyPI](https://img.shields.io/pypi/v/mechanicsdsl-core)](https://pypi.org/project/mechanicsdsl-core/)
[![Python CI](https://github.com/MechanicsDSL/mechanicsdsl/actions/workflows/python-app.yml/badge.svg)](https://github.com/MechanicsDSL/mechanicsdsl/actions/workflows/python-app.yml)
[![Documentation Status](https://readthedocs.org/projects/mechanicsdsl/badge/?version=latest)](https://mechanicsdsl.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17771023.svg)](https://doi.org/10.5281/zenodo.17771023)

*Write a Lagrangian. Get a simulation.*

MechanicsDSL is a language and compiler for mechanical systems. You write the Lagrangian
or Hamiltonian in a LaTeX-like notation. The compiler derives the equations of motion with
SymPy, simulates them, and writes them out as standalone code in twelve languages, from
Python and C++ to C for a bare-metal ARM Cortex-M.

```bash
pip install mechanicsdsl-core
```

```python
from mechanics_dsl import PhysicsCompiler

compiler = PhysicsCompiler()
compiler.compile_dsl(r"""
\system{pendulum}
\defvar{theta}{Angle}{rad}
\parameter{m}{1.0}{kg}
\parameter{l}{1.0}{m}
\parameter{g}{9.81}{m/s^2}

\lagrangian{\frac{1}{2} * m * l^2 * \dot{theta}^2 - m * g * l * (1 - \cos{theta})}
\initial{theta=0.5, theta_dot=0.0}
""")

solution = compiler.simulate(t_span=(0, 10), num_points=1000)
compiler.animate(solution)          # or plot_energy, plot_phase_space
```

> **On a version before 2.2.2? Please upgrade.** Earlier versions skipped any statement they
> could not read and simulated what was left, reporting success. See
> [Project status](#project-status).

If you would rather not write Python,
[MechanicsDSL Studio](https://github.com/MechanicsDSL/mechanicsdsl-desktop) is a desktop
app for Windows and macOS that does the same with sliders, animation and plots.

## What it does

| | |
|---|---|
| **Derives** | Equations of motion from a Lagrangian or Hamiltonian, with holonomic, non-holonomic and rolling constraints, external forces and Rayleigh dissipation |
| **Simulates** | Adaptive and symplectic integrators, with an optional JAX backend for GPUs and automatic differentiation |
| **Generates code** | Twelve targets, listed below |
| **Shapes motion** | Commands that move a crane, arm or boom without leaving it swinging, written as C for the controller |
| **Fits models** | Parameter estimation, sensitivity analysis and MCMC uncertainty |
| **Works where you do** | Python, the `mechanicsdsl` command, `%%mechanicsdsl` cells in Jupyter |

Optional extras:

```bash
pip install "mechanicsdsl-core[jax]"      # GPU and automatic differentiation
pip install "mechanicsdsl-core[jupyter]"  # notebook cells
pip install "mechanicsdsl-core[all]"      # everything
```

Python 3.9 or later; tested on 3.10 to 3.13.

## From the command line

```bash
mechanicsdsl presets                                  # built-in systems
mechanicsdsl run pendulum.mdsl --t-span 0,20 --animate
mechanicsdsl compile pendulum.mdsl --target cpp
mechanicsdsl shape crane.mdsl --drive x               # input shaping
```

## Code generation

| Target | Output |
|--------|--------|
| ARM | Bare-metal Cortex-M, or Raspberry Pi with NEON |
| Arduino | `.ino` sketch |
| C++ | CMake project with solver |
| CUDA | GPU-parallel solver |
| Fortran | F90 with LAPACK |
| JavaScript | Browser or Node.js |
| Julia | DifferentialEquations.jl |
| MATLAB | `.m` script with `ode45` |
| OpenMP | Multi-threaded C++ |
| Python | NumPy and SciPy script |
| Rust | Cargo project, `no_std` option |
| WebAssembly | Emscripten |

```python
from mechanics_dsl.codegen.rust import RustGenerator

RustGenerator(
    system_name="pendulum",
    coordinates=compiler.get_coordinates(),
    parameters=compiler.simulator.parameters,
    initial_conditions=compiler.initial_conditions,
    equations=compiler.equations,
).generate("pendulum.rs")
```

The ARM output is checked by cross-compiling five representative systems for the Cortex-M4
with `arm-none-eabi-gcc -Wall -Wextra` and no warnings. If a system needs a mathematics
function that bare metal cannot provide, the generated file stops with an `#error` naming
it. Generated code is not tuned for speed.

A Modelica model can also be written, through `mechanics_dsl.integrations.modelica`, for a
Modelica tool to compile.

## How far to trust it

- **Test suite.** Over 2,200 automated tests, on Python 3.10 to 3.13.
- **Stress suite.** 55 cases chosen before measurement to break an engine: many degrees of
  freedom, closed loops, redundant constraints, near-singular mass matrices, extreme mass
  ratios and deeply nested expressions. None returned a wrong answer while reporting
  success.
- **Independent reference.** Compared with Drake and SymPy, and judged by a closed-form
  reference written in NumPy alone. On every case both could compute, MechanicsDSL agrees
  with it to 5.5 × 10⁻¹⁵ relative or better. The reference covers 31 of the 55 cases.
- **What that did not catch.** Two defects that gave wrong answers, fixed in 2.2.1 and
  2.2.2, got past both suites: every stress case was correctly written, and none declared a
  coordinate as `Length`. Treat the results above as evidence about those 55 cases, not a
  guarantee about yours, and check a known result before relying on a new model.
- **Scope.** All of this covers classical mechanics only.

Scripts, results and limits are in
[`stress_suite/`](https://github.com/MechanicsDSL/mechanicsdsl/tree/main/stress_suite),
archived at [doi:10.5281/zenodo.22315172](https://doi.org/10.5281/zenodo.22315172).

## Physics coverage

**Classical mechanics** is the core of the project: Lagrangian and Hamiltonian systems,
constraints, dissipation, stability, Noether's theorem, central forces, canonical
transformations, normal modes, rigid bodies, perturbation theory, collisions, scattering,
variable-mass systems and continuous media.

<details>
<summary>Other domains, outside the stress suite</summary>

- **Quantum mechanics**: bound states, scattering, tunnelling, WKB, the hydrogen atom.
- **Electromagnetism**: Lorentz force, cyclotron motion, plane waves, antennas, waveguides, Penning traps.
- **Relativity**: Lorentz boosts, four-vectors, Doppler effect; Schwarzschild and Kerr metrics, geodesics, lensing, FLRW cosmology.
- **Statistical mechanics and thermodynamics**: ensembles, Boltzmann, Fermi-Dirac and Bose-Einstein distributions, the Ising model, heat engines, phase transitions.
- **Fluid dynamics**: smoothed-particle hydrodynamics with Poly6, Spiky and viscosity kernels.

</details>

## Examples

[`examples/`](https://github.com/MechanicsDSL/mechanicsdsl/tree/main/examples) has more than
40 Python scripts and 30 notebooks, from a harmonic oscillator to fluid dynamics.

## Related repositories

| Repository | For |
|------------|-----|
| [mechanicsdsl-desktop](https://github.com/MechanicsDSL/mechanicsdsl-desktop) | MechanicsDSL Studio, the desktop app |
| [mechanicsdsl-embedded](https://github.com/MechanicsDSL/mechanicsdsl-embedded) | Arduino, Raspberry Pi, Cortex-M, embedded Rust |
| [mechanicsdsl-ros2](https://github.com/MechanicsDSL/mechanicsdsl-ros2) | ROS2 packages |
| [mechanicsdsl-unity](https://github.com/MechanicsDSL/mechanicsdsl-unity) | Unity, Unreal Engine, Godot, .NET |
| [mechanicsdsl-notebooks](https://github.com/MechanicsDSL/mechanicsdsl-notebooks) | Worked and generated notebooks |
| [mechanicsdsl-datasets](https://github.com/MechanicsDSL/mechanicsdsl-datasets) | Trajectories with known parameters |

## Project status

Under active development; **2.2.x is the current line**. Three releases fixed defects that
gave wrong answers while reporting success, so anyone on an earlier version should
upgrade:

- **2.2.2** (December 2026): a statement with a mistake in it was skipped. A misspelt
  `\force`, or `\initial{theta: 0.5}` with a colon, gave a simulation without it.
- **2.2.1** (December 2026): a coordinate declared as `Length` was held at 1.0 in the
  equations of motion. Present since at least 2.0.0.
- **2.1.3**: Hamiltonian systems with coupled momenta, and some constrained Lagrangian
  systems, did not move; the Modelica export wrote a placeholder in place of an equation;
  most command-line targets failed.

The [changelog](https://github.com/MechanicsDSL/mechanicsdsl/blob/main/CHANGELOG.md) has the
full list. Issues, pull requests and accounts of how you use it are welcome.

## Documentation

Tutorials and the full language reference: **[mechanicsdsl.readthedocs.io](https://mechanicsdsl.readthedocs.io/)**

## Citing

> Parsons, N. *MechanicsDSL: A Domain-Specific Language and compiler for physical systems* (v2.2.2). Zenodo. [doi:10.5281/zenodo.17771023](https://doi.org/10.5281/zenodo.17771023)

Metadata is in [`CITATION.cff`](https://github.com/MechanicsDSL/mechanicsdsl/blob/main/CITATION.cff).

## Contributing

See [CONTRIBUTING.md](https://github.com/MechanicsDSL/mechanicsdsl/blob/main/CONTRIBUTING.md).

## License

MIT; see [LICENSE](https://github.com/MechanicsDSL/mechanicsdsl/blob/main/LICENSE).

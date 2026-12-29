# Changelog

All notable changes to MechanicsDSL will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.2.2] - 2026-12-28

### Fixed

- **Statements that could not be read were skipped, and the rest was reported as a
  success.** The simulation was then of a different system: without its damping, without
  a constant, or started from zero. `compile_dsl()` now fails and says what is wrong and
  on which line. This covers:
  - a statement with a syntax error, such as `\initial{theta: 0.5}` with a colon in place
    of `=`
  - an unknown or misspelt command, such as `\forse`; the message suggests the nearest one
  - a starting value for a name the system does not have
  - a symbol in the equations with no value, which used to freeze that coordinate
  - an `\import` that cannot be found or read
  - an unknown shape in `\region`
- `simulate()` after a failed `compile_dsl()` returned success with empty arrays. It now
  fails and gives the reason.
- Units written with a dot, such as `N.s/m`, and empty units made the compiler drop the
  whole `\parameter` or `\defvar`.
- Only the first `\region` after a `\boundary` was read, so a tank had one wall.
- `\import{file.mdsl}` could not be read because of the dot in the name.
- C++ could not be generated for a fluid.
- Example scripts, notebooks and a benchmark that did not run, or that used a
  `\dissipation` command that has never existed. The command is `\rayleigh`.

### Changed

- A specification that compiled before may now be refused. If so, the earlier version was
  ignoring part of it, and its results should be checked. `\target` and `\plot` have no
  effect on the physics, so they are still ignored, with a warning.


## [2.2.1] - 2026-12-27

### Fixed

- **Wrong results reported as success.** A coordinate declared as
  `Length`, such as `\defvar{x}{Length}{m}`, was also given a default
  parameter value of 1.0, and the simulator used that value in place of the moving
  coordinate. The derived equations were right but the trajectory was wrong. The
  defect is in every release checked, back to 2.0.0. If you simulated a system with a
  coordinate declared as `Length`, run it again. Coordinates declared
  as `Position` or `Angle` were not affected.
- The REPL banner shows the installed version.

### Changed

- Large systems derive faster: coordinates and their derivatives are now replaced in
  one pass, without expanding the equations first.

### Removed

- Placeholder folders `assets/` and `contrib/`, the v2.0 test runner, and six
  documentation pages that newer pages had replaced.

### Documentation

- Study reports moved from `docs/` to `docs/reports/`.
- The online changelog now follows this file. It had stopped at 1.2.1.

## [2.2.0] - 2026-12-27

### Added

- **Input shaping** (`mechanics_dsl.control`): move a crane, arm or boom without
  leaving it swinging. `SwayModel` finds how a compiled system swings when chosen
  coordinates are driven, `InputShaper` designs the command filter (ZV, ZVD or
  ZVDD, for one or several modes), and `to_c()` writes it as a C99 header.
- `mechanicsdsl shape FILE --drive COORDINATE` does the same from the command line.
- `PhysicsCompiler.mass_matrix_form()` returns the equations as `M q'' = F`.
- `compile_dsl(..., closed_form=False)` keeps the mass matrix and skips solving for
  each acceleration symbolically. A crane with a hook and load compiles in about
  1 s, not 40.
- Example systems `gantry_crane.mdsl` and `crane_with_hook.mdsl`.

## [2.1.4] - 2026-11-01

### Code generation: every target now checked against a reference solution

The generated programs were compiled, run and compared with an independent
solution of the same equations (SciPy DOP853 at rtol 1e-12) for eleven targets
and twelve systems. Several produced wrong numbers, or did not compile, for
ordinary systems. **If you used exported Rust, Fortran, OpenMP, Python or
JavaScript (adaptive) code, re-run it with this version.**

### Fixed

- **Rust: wrong equations for coupled systems.** SymPy's Rust printer drops
  the brackets round a sum multiplied by `.recip()` when the symbols carry
  assumptions, so `(a + b)/c` became `a + b*c.recip()`. The exported double
  pendulum, pendulum on a cart and elastic pendulum left the true motion
  within two seconds. Expressions are now printed with plain
  symbols and every literal as `f64` (`2_f64*x`), and `PI` and `E` are imported.
- **Rust, JavaScript, Fortran, C/C++: name clashes.** A parameter called `k2`
  collided with an RK4 stage (Rust refuses to compile), a coordinate called `y`
  with the state array (JavaScript and Rust), `gamma`, `y1` or `j0` with the C
  maths library, `lambda` with a Python keyword, and `M` with `m` in Fortran.
  Coordinates and parameters whose names clash with anything the generated
  program, a target language or the C library uses now get a trailing
  underscore, the same for every target (`CodeGenerator.renamed` maps them back).
- **Energy functions were wrong for every target that had one.** The parser's
  symbols are `real=True`, the generator's were plain, so `diff(L, x_dot)` was
  zero: T came out as 0 and the "energy" as -L, with the parameters left
  unsubstituted. All expressions are now rebuilt with plain symbols.
  JavaScript, Fortran and MATLAB, which printed a kinetic-only "approximate"
  energy, now use T + V from the Lagrangian (NaN without one).
- **Fortran did not compile** (`y_temp(DP)`, an expression passed to an
  `intent(inout)` argument, and `# noqa` inside the source). The adaptive step
  now accepts or rejects steps and never advances time on a rejected one, the
  CSV header matches the column order, and steps are 0.001 s like C++.
- **CUDA's CPU reference and the SPH template did not compile**: `# noqa: E501`
  had been written into the C++. MATLAB had the same in a `fprintf` line.
- **OpenMP wrote a perturbed trajectory.** System 0, the one saved to the CSV,
  started 0.005 away from the initial conditions in every component.
- **Python used SciPy's default tolerances** (rtol 1e-3), which drift by about
  1% on a pendulum in ten seconds. Now rtol 1e-9, atol 1e-12, adjustable.
- **JavaScript adaptive stepping recorded the wrong times.** Time advanced by
  the *next* step size, and rejected steps still advanced it. Fixed steps are
  now counted rather than accumulated, and running the file in Node writes
  `<name>_results.csv`.
- **Arduino and WebAssembly ignored the stage time.** The right-hand side saw
  `t` at the start of the step, so forced systems were only first-order
  accurate in time. The stage time is now passed in.
- **Bare-metal ARM maths was wrong beyond small angles.** `arm_sinf` was a
  fifth-order Taylor series with no range reduction (0.71 for sin 2.5, true
  value 0.60) and `arm_sqrtf` lost accuracy for large arguments. Both are now
  accurate to about 1e-7, and `physics_step` uses RK4 instead of Euler. The
  unused NEON helpers (Taylor sin/cos, an "RK4" that was an Euler step) are
  removed. The ARM CSV names its columns.
- **Systems with four or more coordinates could not be exported.** The
  compiler keeps M q'' = F unsolved for them; export now solves it in closed
  form block by block (diagonal mass matrices, such as particles and N-body
  problems, always work; coupled blocks of up to three coordinates are solved
  symbolically).
- **A `\defvar` whose type was a description was not a coordinate.**
  `\defvar{x4}{Position of mass 4}{m}` fell through to a list of common
  names, so x4 was left out of the coordinates and treated as an unknown
  symbol, and the compile still reported success. A variable whose velocity
  appears in the Lagrangian (or whose momentum appears in the Hamiltonian) is
  now a coordinate unless its type marks it as a constant. Export also refuses
  equations that use a name that is neither a coordinate nor a parameter.
- Exporting a Hamiltonian-form system now says that export needs the
  Lagrangian form, instead of reporting missing equations.

### Added

- `tests/integration/test_codegen_numerical.py`: builds and runs the generated
  program for every target whose toolchain is installed (C++, OpenMP, the CUDA
  CPU reference, Python, Rust, Fortran, JavaScript, WebAssembly as C, ARM C,
  Arduino with a serial shim, MATLAB under Octave) on five systems chosen to
  catch the faults above, and compares the trajectories with a reference.
  Julia and the CUDA GPU kernels are not covered.

## [2.1.3] - 2026-08-15

### Correctness Release

Three pathways produced wrong answers without saying so. **If you used the
bare-metal ARM generator, the Hamiltonian formulation with coupled momenta, or
relied on a `success` result from a system whose mass matrix is degenerate, the
output you got from 2.1.2 and earlier on those paths may be wrong.** Re-run
anything that matters. The rest of this release is the hardening that keeps the
same class of failure from recurring silently.

### Fixed

- **The bare-metal ARM generator emitted a hardcoded pendulum for every
  system, and left state uninitialised.** `codegen/arm.py`'s embedded
  template ignored the compiled equations entirely and wrote a two-element
  pendulum right-hand side with a literal `9.81`, whatever system you handed
  it. A 3-DOF system produced `#define DIM 6` with only `dydt[0]` and
  `dydt[1]` assigned; the integration loop then accumulated uninitialised
  stack memory from `dydt[2:]` into the state on every step. Both the physics
  and the memory safety were wrong, and the generated C compiled cleanly, so
  nothing surfaced until you compared against a reference. Every derivative
  slot is now emitted from the system's own equations.

  Alongside that, a bare-metal C printer replaces the previous ad-hoc
  conversion: small integer powers become repeated multiplication instead of
  `pow()`, `sin`/`cos`/`sqrt` route to the template's `arm_*` helpers, and
  literals stay single-precision. Anything that still genuinely requires libm
  now emits an `#error` at compile time, naming the function, rather than
  failing at link with an opaque message. Parameters are emitted under their
  sympy symbol names rather than an upper-cased `#define` that nothing
  referenced, and unused parameters get `(void)` casts so a parameter that
  cancels out of the equations no longer trips `-Wunused-const-variable`.

- **An inlined integer power in a denominator dropped its parentheses.** The
  embedded printer returned a bare product for `x**n`, and sympy's `Mul`
  printer splices a denominator's base directly after `/`, so `a/b**2`
  emitted `a/b*b` — which evaluates to `a`. It compiled without a warning and
  simulated a different system. Verified by randomised numerical comparison
  against the symbolic source across squared and cubed denominators, roots
  over powers, and sums raised to powers, and by cross-compiling for
  Cortex-M4.

- **The Hamiltonian pathway silently degenerated on coupled momenta.** The
  Legendre transform solved each velocity from its own momentum relation one
  at a time. That is only valid when the momenta are uncoupled; when they are
  not, the substitution is partial and the resulting Hamiltonian is not the
  system's. A two-link pendulum compiled, simulated, and never moved — it
  reported success and returned a frozen trajectory. The full momentum system
  is now inverted at once, and a non-invertible momentum relation raises
  rather than producing a Hamiltonian built from partial substitutions.
  `dof_N2` under the Hamiltonian tool goes from frozen to a 0.84 rad swing
  conserving energy to 2.4e-7.

- **Success was reported without consulting the warnings channel.**
  Compilation returned `success=True` even when the symbolic solve had fallen
  back to zero accelerations, leaving the caller holding a placeholder
  instead of physics, with only an advisory note on a side channel to detect
  it. A degenerate solve is now a failure. The one exception is a declared
  variable with no kinetic term, where zero acceleration is the correct
  answer rather than a degeneracy. Likewise, a mass matrix that goes singular
  *during* integration was answered with a minimum-norm least-squares
  solution — well defined mathematically, meaningless physically — logged and
  returned under `success=True`. Those events are now counted and fail the
  simulation.

- **Codegen target list, CLI, and REST surface repaired.** The CLI dispatched
  to `compile_to_<lang>` methods that only existed for C++, so 10 of 11
  targets raised `AttributeError`; it now routes through
  `PhysicsCompiler.export()`. The WASM filename ended in `.wat`, which
  `WasmGenerator` treats as an output directory rather than a file. The REST
  allowlist and `/generators` both omitted `arm` and were separately
  hardcoded; both now derive from `_GENERATOR_REGISTRY` so they cannot drift.
  `ModelicaGenerator` read `simulator.equations` — the lambdified numeric
  form — and emitted a `MECHANICSDSL_CODEGEN_FAILED` poison pill as the
  equation of motion; it now prefers the symbolic `compiler.equations` and
  rejects callables.

- **Generated Rust did not compile.** Parameter constants were emitted
  upper-cased to match Rust convention while the generated equations still
  referenced the original lower-case symbol, so every crate failed with
  undefined-name errors. Names are kept as-is and the
  `non_upper_case_globals` lint is silenced at the crate level.

- **Constrained Lagrangian systems no longer freeze.** Only `dg/dt` was added
  to the augmented system, which is identically zero for a position-only
  constraint, so `lambda` leaked in as an unbound free symbol and the
  compiled accelerations silently evaluated to zero. The acceleration-level
  constraint (the second time derivative of `g`) is now derived and the
  augmented system solved for accelerations and multipliers together.

- **A coordinate named `y` broke C++, OpenMP, and Python codegen.** In C++ the
  coordinate local redeclared the state-vector parameter in the same scope —
  a hard error, not a shadow — so 2D-motion and projectile systems would not
  build. The state parameter is renamed to a non-colliding name; output for
  non-colliding systems is byte-identical to before. Python codegen also now
  emits qualified `np.*` calls, where bare `sin()`/`cos()` had been a runtime
  `NameError`.

- **Signed numeric literals in `\initial` and `\parameter`.** A negative value
  previously voided the entire directive rather than parsing.

### Changed

- **Integration tolerance scales with mass-matrix conditioning.** An
  ill-conditioned mass matrix means a wide spread of normal-mode frequencies —
  the fastest scales as `1/sqrt(det(M))` — so the system packs roughly
  `sqrt(cond)` times more oscillation into the same span. Integrating that at
  a tolerance chosen for benign problems accumulates truncation error per
  oscillation and drifts. The engine already computed the condition number in
  order to warn about it, then ignored it. Tolerance now scales by
  `1/sqrt(cond)`, floored at 1e-13. Measured at cond 2e8: energy drift 3.7e-2
  → 1.7e-6, for 2.1× the evaluations.

- **Mass-matrix inversion is deferred past a coordinate threshold.** Symbolic
  inversion blows up factorially, so beyond the threshold the M-inverse solve
  is handed to a new mass-matrix ODE path evaluated numerically at solve time.
  The same extraction yields a condition-number estimate at the initial state,
  which now warns *before* accuracy degrades rather than only at exact
  singularity.

- **Stiffness detection actually runs.** It was gated on `method == "RK45"`,
  but the adaptive selector had usually already chosen otherwise, so it
  almost never executed; when it did, it logged a suggestion and then
  integrated with the explicit method anyway. It now runs for any explicit
  method and switches to LSODA.

- **README lists twelve generation targets, not thirteen.** Modelica was
  listed as a target; it is an integration that emits a `.mo` model for an
  external tool, and was never in the generator registry.

### Verification

- Full suite: 2194 passed, 11 skipped.
- The four embedded-ARM tests assert on slot coverage and per-coordinate
  expressions rather than on substrings the hardcoded body happened to
  contain. Run against the pre-fix generator they fail; the previous versions
  of these tests passed against it.
- Five representative systems (1-DOF oscillator, pendulum, 2-DOF coupled,
  3-DOF attitude, power-in-denominator) cross-compiled for Cortex-M4 with
  `arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16
  -mfloat-abi=hard -Os -Wall -Wextra`, zero warnings; the libm case emits its
  `#error` as intended.
- Stress suite, previously-silent cases: `dof_N1`/`dof_N2` Hamiltonian and
  `nearsing_e1e-08` all pass; zero silent failures. `dof_N3` Hamiltonian
  remains a timeout at 600s — the symbolic scaling wall, unadjudicated rather
  than wrong, and unchanged from the baseline.

## [2.1.2] - 2026-06-04

### Cleanup & Latent-Bug Release

Closes the high- and medium-priority findings surfaced in the v2.1.1
take-stock review. Every item below corresponds to a real defect or
piece of staleness somebody hit (or would hit) — not speculative
cleanup.

### Fixed

- **`set_parameters` was a no-op in four more places.** v2.1.1 fixed
  this only in `ParameterEstimator`; the same pattern was silently
  broken in:
    - `jupyter/magic.py:210` — `%mdsl_params m=2.0` would print
      "Updated parameters" while the next `%%mechanicsdsl` ran with
      the old values.
    - `integrations/openmao.py:142` — OpenMDAO optimizations explored
      a flat loss surface and "converged" at the initial guess.
    - `integrations/ros2.py:200` — The ROS2 `/parameters` topic
      accepted updates that never reached the running simulation.
    - `server/websocket.py:227` — The WebSocket `params` action
      replied `params_updated` but the next streamed simulation used
      the original constants.
  All four now recompile the lambdified equations after updating
  parameters, the same fix shape as the estimator.
- **LSP server is functional again.** `lsp/server.py:12` imported from
  the pre-1.0 `pygls.lsp.types` namespace; pygls ≥1.0 moved types to
  the standalone `lsprotocol` package and `LanguageServer` to
  `pygls.lsp.server`. With the declared dependency (`pygls>=1.0.0`)
  installed, the server silently set `PYGLS_AVAILABLE = False` and
  refused to start. Migrated to the modern API and verified against
  pygls 2.1.
- **WebSocket `resume` action actually resumes.** `server/websocket.py`
  — `stream_frames()` previously reset `_current_frame` to 0
  unconditionally, so resume-after-pause always restarted from the
  beginning. The handler now restarts only when called for a fresh
  simulation; the resume path continues from the paused frame.
- **WebSocket bookkeeping is bounded.** `_connections` and `_streamers`
  are now a bounded LRU (`MAX_WS_CONNECTIONS = 256`) under a thread
  lock, and the cleanup is unconditional in the `finally` block so a
  non-`WebSocketDisconnect` exception can't leak entries. Mirrors the
  REST session-store fix from v2.1.0.
- **JAX backend test signature.** `tests/integration/test_features_e2e.py`
  was calling `backend.simulate(compiler, t_span, num_points=20)` —
  the real signature is `simulate(equations, t_span, y0, ...)` where
  `equations` is the compiled callable from
  `compile_equations(accelerations, coordinates, parameters)`. The
  test would have errored the moment anyone with JAX installed ran
  it; rewritten to use the right pipeline.

### Changed

- **Stale version strings swept.**
    - `conda-recipe/meta.yaml`: 1.5.1 → 2.1.2 (was six minor versions
      behind).
    - `Dockerfile`, `docker-compose.yml`, `docker-compose.gpu.yml`:
      `mechanicsdsl:2.0` / `mechanicsdsl:2.0-gpu` → `:2.1.2` /
      `:2.1.2-gpu`.
    - `src/mechanics_dsl/repl.py`: REPL banner v2.0.6 → v2.1.2.
    - `# v6.0:` comments scattered across `compiler.py`, `solver/core.py`,
      `symbolic.py` — these referenced an internal pre-release scheme
      that was never the public version. Stripped.
- **Pre-commit `types-all` replaced.** `.pre-commit-config.yaml` —
  `types-all` is deprecated; replaced with `types-setuptools` and
  `types-PyYAML` plus a comment pointing at `mypy --install-types`
  for anything else.
- **REPL exports open with explicit UTF-8 encoding.** `repl.py` —
  `:export json` and `:export csv` now pass `encoding="utf-8"` so
  non-ASCII data isn't mangled on Windows (cp1252 default).
- **README example count.** "30+ examples" → "40+" to match the actual
  count (44 Python + 5 .mdsl).
- **Modelica import** documents the round-trip limitation explicitly:
  the imported `.mdsl` file leaves a `\lagrangian{}` placeholder that
  the user fills in by hand. The previous `% TODO` left users
  guessing whether this would ever work.
- **`quantum/core.py`** documents that returned energies are in
  Joules (SI) by default; pass `hbar=1.0` / `mass=1.0` for natural
  units or do the eV conversion at the call site.
- **`PluginRegistry`** docstring documents the singleton constraint
  (subclassing silently shares state; for isolated registries
  construct a fresh `PluginRegistry()` and pass to `PluginLoader`).

### Added

- 3 LSP smoke tests (`tests/unit/test_lsp_smoke.py`) pinning the
  modern pygls / lsprotocol import surface so a future dependency
  shake-up doesn't silently disable the LSP again.
- 3 WebSocket regression tests (`tests/integration/test_websocket_endpoint.py`)
  covering: streaming a real simulation, session-bookkeeping cleanup,
  and that the `params` action actually triggers a recompile.

### Tests

- 2188 passed, 9 skipped, 0 failed.

---

## [2.1.1] - 2026-05-29

### Quality & Validation Release

Backs up v2.1.0's correctness fixes with verification. Adds physics
validation against textbook closed-form answers, smoke tests for every
codegen backend, and end-to-end tests for the plugin, inverse, and JAX
features. Each batch of new tests surfaced a real bug, all fixed here.

### Added

- **Physics validation suite** (`tests/physics/test_domain_validation.py`,
  11 tests) — every domain module is now spot-checked against a textbook
  closed-form answer: small-angle pendulum period, projectile range,
  Lorentz factor, Schwarzschild radius, hydrogen ground state, harmonic
  oscillator levels, Carnot efficiency, ideal gas law, SPH Poly6 kernel
  normalization, cantilever tip deflection.
- **Codegen smoke tests** (`tests/integration/test_codegen_smoke.py`,
  14 tests + skips) — every backend generates non-trivial output for a
  pendulum, with optional `node --check` and `g++ -fsyntax-only` passes
  where the host tooling is available.
- **Feature end-to-end tests** (`tests/integration/test_features_e2e.py`)
  — plugin file load + invoke, parameter estimator recovery of a known
  ground-truth length, and a JAX-backend pendulum run (skipped when JAX
  isn't installed).
- ``MECHANICSDSL_CODEGEN_FAILED`` sentinel — the new placeholder emitted
  by Unity, Unreal, Modelica, and WASM when a sympy → target-language
  conversion fails. The string deliberately doesn't compile in any of
  those targets so the failure surfaces at build time instead of
  silently producing a `0.0` literal.

### Fixed

- **`ParameterEstimator` actually fits now.** It was setting new parameter
  values on `compiler.simulator.parameters` but never recompiling the
  lambdified equations — the optimizer's loss surface was flat because
  the simulated trajectory always used the original baked-in constants.
  The fit appeared to succeed (`result.success is True`) while returning
  the initial guess unchanged. Now the simulator recompiles its
  equations on every objective evaluation.
- **`CudaGenerator` accepts `hamiltonian=`** like every other generator.
  The new `PhysicsCompiler.export()` passes `hamiltonian=` to all
  backends; CUDA was the only one that rejected it.
- **CUDA and WASM generators write to a file path** (matching
  `PhysicsCompiler.export()`'s contract) in addition to the legacy
  "write to a directory" mode. Calling `.generate("foo.cu")` no longer
  raises `FileExistsError` on Windows.
- **JavaScript output no longer embeds a Python `# noqa: E501` comment**
  inside the generated `console.log(...)` block; Node was rejecting the
  generated file with `SyntaxError`.
- **Domain methods that masked failures as numeric defaults** — silent
  `return 0.0` / `return float("inf")` paths in
  `canonical.compute_action_variable`, `central_forces` precession and
  period integrations, and `scattering` cross-section now return
  `float("nan")` with an ERROR-level log. NaN propagates obviously
  downstream; the old defaults looked like physically valid results.
- **Unity / Unreal / Modelica / WASM** integration codegen no longer emits
  `0.0f /* Error */` (which compiled to silent-zero output in the target
  language). They now emit `MECHANICSDSL_CODEGEN_FAILED("...")` plus an
  ERROR log; the generated target source fails to compile, surfacing
  the conversion problem at the right layer.
- `compile_dsl` initializes `equations` before the formulation branch so
  a DSL with no Lagrangian / Hamiltonian / fluid produces a clear error
  instead of `UnboundLocalError`.
- `tests/unit/test_server_comprehensive.py` previously used non-existent
  `\coordinates` / `\parameters` (plural) DSL keywords; replaced with
  real `\defvar` / `\parameter` syntax. These tests were silently
  skipped before fastapi was installed; now they actually run.
- `tests/test_cli.py::test_cli_version` no longer hardcodes `"2.0"`;
  it now asserts the CLI version tracks the package version.

### Changed

- **`validators.py` fully migrated to Pydantic v2** — `@validator` →
  `@field_validator` (+`@classmethod`), `@root_validator` →
  `@model_validator(mode="after")`, `class Config` →
  `model_config = ConfigDict(...)`. Removes deprecation warnings on
  Pydantic 2.x.
- **Compiler version is single-source** — `compiler.py` no longer carries
  a stale `__version__ = "1.5.0"` fallback; it lazy-loads the real
  version from the package root.

### Tests

- 2182 passing, 9 skipped, 0 failing (was 2155). +27 net tests: 11 physics
  validation, 14 codegen smoke, 3 feature e2e (one skipped).

---

## [2.1.0] - 2026-05-29

### Correctness, Security & Consolidation Release

A focused pass over the compile pipeline, the server, and the package
layout. Most users should upgrade; two behaviors changed in ways callers
may rely on - see **Breaking changes** below.

### Added

- **`\force{coord}{expr}`** — generalized forces can now target a named
  coordinate. The legacy `\force{expr}` form still works but applies
  positionally and now warns when used with a multi-DOF system.
- **`PhysicsCompiler.export(target, filename)`** — public method that
  dispatches to any of the code generators. The server `/export` route
  (previously broken — see Fixed) now uses it.
- **`result["warnings"]`** — `compile_dsl()` now surfaces diagnostics from
  the symbolic solver and the equation compiler instead of silently
  returning zero accelerations. A successful compile with non-empty
  warnings is no longer indistinguishable from a clean one.
- **Public exports for complementary modules** — `NumbaSimulator`,
  `is_numba_available`, `EnergyAnalyzer`, and `StabilityAnalyzer` are now
  importable from `mechanics_dsl` directly.
- **`MAX_SESSIONS = 256`** bound on the server's in-memory session store
  with LRU eviction and a thread lock. Anonymous (no `session_id`)
  requests now get a fresh per-request compiler.
- Regression test suite (`tests/unit/test_v2_1_0_regressions.py`, 24
  tests) and FastAPI end-to-end tests (`tests/integration/
  test_server_endpoints.py`, 10 tests) pinning every fix in this release.

### Changed

- **Visualization package layout** — `src/mechanics_dsl/visualization.py`
  moved into the `visualization/` package as `_legacy.py`. The previous
  `__init__.py` re-loaded the colliding module file via
  `importlib.util.spec_from_file_location`; that hack is gone.
  `MechanicsVisualizer` still re-exports unchanged.
- `requirements.txt` is now a thin pointer at `pyproject.toml` listing
  only the real runtime deps. The `numba`, `pytest`, `black`, and
  `flake8` entries are gone (none of those are runtime dependencies).
- `mypy` `attr-defined` warnings are no longer suppressed — re-enabling
  that check would have caught the broken `/export` route.

### Fixed

- **`compile_dsl()` no longer leaks state between calls.** A reused
  `PhysicsCompiler` previously inherited variables, constraints, forces,
  initial conditions, and simulator parameters from the prior compile;
  the server's reused per-session compiler made this silently corrupt
  subsequent systems. The compiler now resets all per-system state at
  the start of every `compile_dsl()` call.
- **`/export` endpoint** called `compiler.export(target, filename)` —
  a method that did not exist on `PhysicsCompiler`. Now the method
  exists and the route works.
- **Generalized forces are matched by coordinate**, not by list index.
  Previously the i-th `\force` was bound to the i-th coordinate, which
  silently mis-assigned in any multi-DOF system.
- **Symbolic solver diagnostics surface** through `result["warnings"]`
  instead of being swallowed. `solve_for_accelerations` previously
  returned `0` on every failure path and the compile still reported
  `success: True`.
- **`compile_to_cpp` argv hardening** — the generated source path is
  normalized to absolute so a filename starting with `-` cannot be
  reinterpreted as a g++ flag.
- **Symbolic cache key** is now `str(expr)` instead of
  `str(hash(str(expr)))`. The previous hash-of-string keys could
  collide and return wrong cached SymPy expressions.
- `compile_dsl` initialises `equations` before the formulation branch so
  a Lagrangian-less / Hamiltonian-less / fluid-less input gets a clear
  error rather than `UnboundLocalError`.

### Security

- **Pickle deserialization is opt-in.**
  `SystemSerializer.load_pickle`, `deserialize_solution`,
  `SystemSerializer.import_system`, and
  `PhysicsCompiler.import_system` now refuse `.pkl` / `.pickle` files
  by default and require an explicit `allow_pickle=True` argument.
  Pickle can execute arbitrary code; the previous default was unsafe
  for any file the user did not produce themselves.
- **Server session DoS** mitigated — the session store is bounded and
  the default session is no longer a shared mutable compiler across
  anonymous requests.
- **Rate limiter** keys anonymous traffic under `"anonymous"` so it
  can't be bypassed by simply omitting `session_id`.
- **Tokenizer rejects unrecognized characters** with a precise position
  (was silently dropping them). Malformed DSL is now an error at the
  earliest stage, not surprise behavior downstream.

### Removed

- `src/mechanics_dsl/compiler_pkg/` — zero references anywhere in the
  codebase. Dead.
- `src/mechanics_dsl/utils/units.py` — a verbatim duplicate of the
  top-level `units.py`. Only its own test imported it.
- `src/mechanics_dsl/error_handling.py` and its test — imported only
  by the test itself, never wired into the package. Use the
  `exceptions` module instead.

### Breaking changes

- **Pickle is no longer loaded by default.** Code that did
  `import_system("system.pkl")` must now pass `allow_pickle=True`. JSON
  loading is unaffected.
- **The tokenizer rejects unknown characters.** DSL sources that
  previously parsed by silently dropping `@`, `&`, etc. now raise a
  `ValueError` at compile time.

### Migration

```python
# Before
state = PhysicsCompiler.import_system("system.pkl")

# After (only if you produced the file yourself)
state = PhysicsCompiler.import_system("system.pkl", allow_pickle=True)
```

```latex
% Before - works on 1-DOF, silently wrong on multi-DOF
\force{F_drive}

% After - explicit target, multi-DOF safe
\force{theta}{F_drive}
```

---

## [2.0.7] - 2026-01-30

### Changed

- Version bumped to 2.0.7
- Internal code quality improvements

---

## [2.0.6] - 2026-01-18

### Integration & Infrastructure Release

This release fixes critical issues with code generation integrations and Docker builds.

### Fixed

#### Game Engine Integrations
- **Unity Generator** — Now converts sympy equations to real C# code using `sympy_to_csharp()`
- **Unreal Generator** — Now converts sympy equations to real C++ code with FMath functions
- **Modelica Generator** — Now converts sympy equations to Modelica syntax

#### Docker Build
- Fixed `repository name must be lowercase` error in GPU image builds
- Fixed `Unable to get ACTIONS_ID_TOKEN_REQUEST_URL` attestation error
- Added `id-token: write` permission for provenance attestation

### Added

- **DSL File Imports** — `\import{filename}` directive for composable physics systems
- **CPU SPH Fallback** — Full CPU implementation when CUDA is unavailable (~200 lines C++)
- **Integration Tests** — New `tests/test_integrations.py` with 12 tests

### Changed

- Improved type hints in `repl.py` and `presets.py`
- Version bumped to 2.0.6

---

## [2.0.5] - 2026-01-17

### Interactive Mode & Presets Release

This release adds an interactive REPL, built-in physics presets, and improved test infrastructure.

### Added

#### Interactive REPL
- **`mechanicsdsl repl`** — Interactive shell for experimenting with DSL
  - `:load <file>` — Load DSL from file
  - `:preset <name>` — Load built-in preset (pendulum, orbit, etc.)
  - `:compile` — Compile current buffer
  - `:run [t]` — Run simulation
  - `:plot [var]` — Plot results
  - `:export <fmt>` — Export to JSON/CSV/NumPy
  - Command history with readline support

#### Presets Library (`src/mechanics_dsl/presets.py`)
- **Classical Mechanics**: pendulum, double_pendulum, spring_mass, damped_oscillator, projectile, coupled_oscillators
- **Celestial Mechanics**: kepler_orbit, three_body_figure8
- **`mechanicsdsl presets`** — List all available presets

### Fixed

- **CLI tests** — Rewrote to use direct function imports instead of subprocess, fixing CI on all Python versions
- **Version consistency** — All version strings now synchronized at 2.0.5

### Changed

- Bumped version to 2.0.5
- CLI tests now use `unittest.mock` for reliability

---

## [2.0.1] - 2026-01-17

### Developer Experience & Documentation Release

This release adds a command-line interface, expanded tutorials, internationalization infrastructure, and quality-of-life improvements following the v2.0.0 enterprise release.

### Added

#### Command-Line Interface
- **`mechanicsdsl` CLI** (`src/mechanics_dsl/cli.py`)
  - `mechanicsdsl compile <input> --target <lang>` — Generate code in 11 languages
  - `mechanicsdsl run <input> --t-span 0,10 --animate` — Run simulations
  - `mechanicsdsl export <input> --format csv` — Export results (JSON, CSV, NumPy)
  - `mechanicsdsl validate <input>` — Validate DSL files without running
  - `mechanicsdsl info` — Show version and system capabilities
- **Shell Completion** — Bash, Zsh, and Fish autocomplete scripts

#### New Tutorials
- **Quantum Mechanics** (`tutorials/04_quantum_mechanics.ipynb`) — Tunneling, wavefunctions, hydrogen atom, WKB approximation
- **General Relativity** (`tutorials/05_general_relativity.ipynb`) — Schwarzschild geodesics, light bending, Einstein rings
- **Statistical Mechanics** (`tutorials/06_statistical_mechanics.ipynb`) — Ensembles, partition functions, Fermi-Dirac/Bose-Einstein, Ising model

#### Documentation
- **Examples Gallery** (`GALLERY.md`) — Curated showcase of all 9 physics domains with code examples
- **DEMO.md** — Quick one-liner examples for demos and presentations
- **Internationalization** (`docs/translations/`) — README stubs in Chinese, Japanese, German, Russian

#### Example Files
- **Standalone DSL files** (`examples/dsl/`) — Ready-to-run `.mdsl` files for CLI
  - `pendulum.mdsl`, `double_pendulum.mdsl`, `kepler_orbit.mdsl`, `damped_oscillator.mdsl`

#### Developer Tools
- **Benchmark Script** (`benchmarks/quick_benchmark.py`) — One-liner performance demonstration
- **CLI Unit Tests** (`tests/test_cli.py`) — Comprehensive CLI test coverage
- **VS Code Snippets** — New snippets for quantum, GR, fluids, statistical mechanics
- **Progress Bar** — tqdm integration for long simulations

### Changed

- Bumped version to 2.0.1
- Added Python 3.14 classifier to `pyproject.toml`
- Updated web demo stats to reflect 19 countries adoption
- Updated tutorials README with new tutorials

### Adoption Metrics

First 3 hours after v2.0.0 release:
- **17 countries** downloading (9 new countries)
- **6 enterprise mirrors** syncing (including new Philippine organization)
- **Real pip installs** on Debian and Ubuntu workstations

---

## [2.0.0] - 2026-01-16

### Embedded Support

This release adds comprehensive support for ARM/embedded platforms and code generation.

### Added

#### Deployment
- **Docker Support** - Multi-stage Dockerfile with CPU and GPU variants
  - `Dockerfile` - Production-ready container image
  - `docker-compose.yml` - API server, Jupyter, and worker services
  - `docker-compose.gpu.yml` - NVIDIA GPU override for CUDA acceleration
- **Deployment Guide** (`docs/deployment.md`)
  - Docker and Kubernetes deployment instructions
  - Internal PyPI mirror setup (Nexus, bandersnatch)
  - Security sandboxing and monitoring configuration

#### ARM & Embedded Platform Support
- **Raspberry Pi Examples** (`examples/embedded/`)
  - `raspberry_pi_pendulum.py` - Complete demo with C++ export
  - `raspberry_pi_imu.py` - MPU6050 IMU integration with sensor fusion
- **ARM Optimization Guide** (`docs/arm_optimization.md`)
  - Platform compatibility matrix
  - Performance tuning for Pi 3/4/5
  - Real-time control examples
- **Optional embedded dependencies** - `pip install mechanicsdsl-core[embedded]`

#### Code Generation
- **C++ CMake Support** (`codegen/cpp.py`)
  - New `generate_cmake()` method for CMakeLists.txt generation
  - New `generate_project()` for complete project scaffolding
  - ARM/NEON optimization detection
  - Cross-compilation hints for Raspberry Pi
- **Rust Cargo Support** (`codegen/rust.py`)
  - New `generate_cargo_toml()` for Rust project setup
  - New `generate_project()` with embedded (`no_std`) option
  - ARM cross-compilation support

#### CI/CD Improvements
- **Python 3.14 Testing** - Added Python 3.14-dev to CI matrix (experimental)
- **Extended Python Classifiers** - Added 3.8-3.13 individual classifiers
- **Comprehensive Keywords** - Added `embedded`, `raspberry-pi`, `arm`, `gpu`, `cuda`

### Changed

- Bumped version to 2.0.0
- Updated `pyproject.toml` with new classifiers and keywords
- Black configuration extended to Python 3.13


## [1.5.1] - 2026-01-11

### Added

#### Architecture Improvements
- **Variable Registry Module** (`utils/registry.py`) - Centralized variable type classification
  - Replaces hardcoded coordinate/constant detection logic
  - Extensible `VariableCategory` enum and classification functions
  - `is_likely_coordinate()`, `is_constant_type()`, `classify_variable()` utilities

- **Solver Package Migration** - Created modular `solver/` package
  - `solver/core.py` - Main NumericalSimulator class (725 lines)
  - `solver/__init__.py` - Clean public API
  - Deleted legacy `solver.py` module

- **Protocol-based Typing** (`protocols.py`) - Structural typing support
  - `SimulatableProtocol`, `CompilableProtocol`, `VisualizableProtocol`
  - `CodeGeneratorProtocol`, `PhysicsDomainProtocol`
  - Runtime-checkable for duck-typing validation

- **Actionable Exception Classes** (`exceptions.py`) - 14 new exception types
  - `MechanicsDSLError` base class with suggestions and docs links
  - `NoLagrangianError`, `NoCoordinatesError`, `IntegrationError`
  - Each exception provides actionable suggestions for fixing errors

- **Expanded Constants** - 50+ magic numbers moved to `utils/config.py`
  - Physical constants: `STANDARD_GRAVITY`, `SPEED_OF_LIGHT`, `HBAR`
  - Numerical constants: `DEFAULT_NUM_POINTS`, `SINGULARITY_THRESHOLD`
  - Visualization: `DEFAULT_DPI`, `ACCENT_COLOR`, `WARNING_COLOR`
  - Cache/file limits: `MAX_PATH_LENGTH`, `MAX_FILE_SIZE`

#### Security Enhancements
- **Pickle Security Warning** - Added explicit warning when loading pickle files
  - Warns users about arbitrary code execution risks
  - Recommends JSON format for untrusted data
  
- **Enhanced File Path Validation** - Comprehensive security checks
  - Null byte injection prevention
  - Path traversal (`..`) detection
  - Special character filtering
  - Symlink attack prevention (optional)
  - Excessive path length check

#### Developer Experience
- **VS Code Extension Enhancements**
  - 15+ snippets for common physics systems (pendulum, oscillator, fluid)
  - Version sync with package (now v1.5.0)
  - Added snippet support and better metadata

- **Pre-commit Hooks** - Enhanced code quality automation
  - `isort` - Import sorting
  - `bandit` - Security vulnerability scanning
  - `docformatter` - Consistent docstring formatting
  - Additional pre-commit-hooks (check-ast, check-docstring-first)

- **CI/CD Pipeline Improvements**
  - `mypy` runs on all Python versions (was only 3.11)
  - Benchmark tests with `pytest-benchmark`
  - Lint job with `black`, `isort`, `flake8`
  - Security scanning job with `bandit`

- **Pytest Markers** - Test categorization
  - `@pytest.mark.slow` - Long-running tests
  - `@pytest.mark.gpu_required` - GPU-dependent tests
  - `@pytest.mark.physics_validation` - Physics correctness checks
  - `@pytest.mark.performance` - Benchmark tests

#### Documentation
- **Expanded Fluid Dynamics Docs** - 38 → 250+ lines
  - Comprehensive SPH theory
  - Code examples for all features
  - Kernel descriptions and boundary handling

- **Updated Binder Environment**
  - JupyterLab support
  - Flexible Python version (3.9-3.12)
  - Additional packages (ipywidgets, hypothesis)

- **Updated Conda Recipe**
  - Version 1.5.0
  - Expanded test suite
  - Better feature description

### Changed

#### Code Organization
- **Parser Package Migration Complete** - Deleted legacy `parser.py` (1,030 lines)
  - All imports now use the modular `parser/` package structure
  - Backward compatible - no import changes required
  
- **Solver Package Migration** - Deleted legacy `solver.py` (700+ lines)
  - All functionality now in `solver/` package

- **Module Exports** - Added `__all__` to core modules
  - `symbolic.py`, `solver.py`, `visualization.py`
  - Clearer public API definition
   
#### Configuration
- **Config.to_dict()** - Now exports all v6.0 properties (was missing 11 fields)
- **Config.from_dict()** - Now uses property setters for proper validation

### Fixed
- Version string mismatch between `compiler.py` (was 1.4.0) and package (1.5.0)

### Improved
- Enhanced docstrings throughout with `Warning:` sections for security-sensitive APIs
- Improved error messages to be more actionable with suggestions
- All 1,052 unit tests passing

---

## [1.4.0] - 2026-01-04

### Added

#### New Physics Domains
- **9 New Physics Domains** with rigorous implementations:
  - `mechanics_dsl.domains.quantum/` - Quantum mechanics (tunneling, finite well, hydrogen atom)
  - `mechanics_dsl.domains.electromagnetic/` - Electromagnetic field theory
  - `mechanics_dsl.domains.relativistic/` - Special and general relativity
  - `mechanics_dsl.domains.statistical_mechanics/` - Statistical mechanics
  - `mechanics_dsl.domains.thermodynamics/` - Thermodynamics

#### Testing
- **1,465+ unit tests** with comprehensive coverage
- Property-based testing with Hypothesis
- Graceful test skipping when optional dependencies not installed

#### Tooling
- **VS Code Extension** for MechanicsDSL syntax highlighting
- **Conda Recipe** for conda-forge distribution
- **py.typed** marker for PEP 561 compliance
- **MyPy CI** for static type checking
- **Binder support** for interactive notebooks

### Fixed
- Improved error handling in `animate_fluid` for file validation and missing columns
- Visualization tests updated to match new Animator API
- DSL syntax fixes in property tests (curly braces for functions)

### Changed
- Enhanced test infrastructure with 270+ new unit tests
- Improved code coverage across all modules

---

## [1.2.3] - 2025-12-06

### Added
- `HamiltonJacobi.solve()` method for solving Hamilton-Jacobi equations with an intuitive API

---

## [1.2.2] - 2025-12-06

### Added

#### Classical Mechanics Modules
- **13 New Physics Modules** in `mechanics_dsl.classical/`:
  - `central_force.py` - Central force problems (orbits, scattering)
  - `coupled_oscillators.py` - Coupled harmonic oscillators
  - `damped_driven.py` - Damped and driven oscillators
  - `elastic_collision.py` - Elastic collision mechanics
  - `gravitational.py` - N-body gravitational systems
  - `gyroscope.py` - Gyroscopic motion and precession
  - `noninertial.py` - Non-inertial reference frames
  - `projectile.py` - Projectile motion with drag
  - `rigid_body_dynamics.py` - Rigid body motion
  - `rotating_frame.py` - Rotating reference frames
  - `small_oscillations.py` - Small oscillation analysis
  - `variational.py` - Variational methods
  - `virtual_work.py` - Virtual work principles

#### Code Generation Backends
- **5 New Code Generators** in `mechanics_dsl.codegen/`:
  - `julia.py` - Julia code generation (DifferentialEquations.jl)
  - `rust.py` - Rust code generation (nalgebra/ode_solvers)
  - `matlab.py` - MATLAB/Octave code generation
  - `fortran.py` - Modern Fortran code generation
  - `javascript.py` - JavaScript/Node.js code generation

#### Jupyter Notebooks
- **30+ Interactive Notebooks** in `examples/notebooks/`:
  - Beginner tutorials (pendulum, oscillator, projectile)
  - Intermediate examples (double pendulum, coupled systems)
  - Advanced topics (Hamiltonian, Lagrangian, rigid body)
  - Tools demonstrations (visualization, code generation)
  - Fluids and celestial mechanics examples

#### Documentation
- Comprehensive documentation for all 13 new classical mechanics modules
- API references with theory explanations and usage examples
- Updated `docs/index.rst` with new module documentation
- Updated `README.md` with expanded feature list

### Fixed
- Test suite now passes 100% (47/47 tests)
- Fixed DSL syntax issues in `test_compiler.py`
- Fixed acceleration key format in `test_solver.py`
- Corrected method names in `test_visualization.py`
- Fixed validation behavior in `test_energy.py`
- Fixed `Config` attribute error (`default_trail_length`)

### Changed
- Improved test coverage across all modules
- Enhanced backward compatibility imports

---

## [1.2.0] - 2025-12-31

### Added

#### New Package Structure
- **`mechanics_dsl.utils/`** - Modular utilities package
  - `logging.py` - Centralized logging configuration
  - `config.py` - Configuration management and constants
  - `caching.py` - LRU cache implementation
  - `profiling.py` - Performance monitoring and timeouts
  - `validation.py` - Input validation functions
  - `units.py` - Physical units system

- **`mechanics_dsl.core/`** - Core compiler infrastructure
  - Reorganized `compiler.py`, `parser.py`, `symbolic.py`, `solver.py`
  - Updated imports for new package structure

- **`mechanics_dsl.domains/`** - Physics domain implementations
  - `base.py` - Abstract `PhysicsDomain` class
  - `classical/` - Lagrangian, Hamiltonian, constraints, rigid body
  - `fluids/` - SPH simulation, boundary conditions

- **`mechanics_dsl.visualization/`** - Modular visualization
  - `animator.py` - Animation classes
  - `plotter.py` - General plotting utilities
  - `phase_space.py` - Phase space and Poincaré sections

- **`mechanics_dsl.analysis/`** - Analysis tools
  - `energy.py` - Energy conservation analysis
  - `stability.py` - Fixed point and eigenvalue analysis

- **`mechanics_dsl.codegen/`** - Code generation backends
  - `base.py` - Abstract `CodeGenerator` class
  - `python.py` - Python/NumPy code generation
  - Improved C++ templates

- **`mechanics_dsl.io/`** - I/O utilities
  - `serialization.py` - JSON/pickle serialization
  - `export.py` - CSV and JSON exporters

#### Documentation
- Complete rewrite of documentation with extensive API reference
- 8 detailed tutorials covering various physics scenarios
- DSL syntax reference with all commands
- Advanced topics guide

### Changed
- Reorganized package structure for better modularity
- Improved backward compatibility with legacy imports
- Enhanced error messages throughout

### Fixed
- Various import path issues
- Profiling conflicts with nested decorators

### Deprecated
- Direct imports from `mechanics_dsl.utils` (monolithic) - use submodules
- `MechanicsVisualizer` - use modular `Animator`, `Plotter`, `PhaseSpaceVisualizer`

---

## [1.1.0] - 2025-09-01

### Added
- SPH fluid dynamics support
- WebAssembly code generation
- Hamiltonian formulation support
- Non-holonomic constraints
- Performance monitoring utilities

### Changed
- Improved symbolic simplification
- Better stiffness detection
- Enhanced visualization

---

## [1.0.0] - 2025-06-15

### Added
- Initial release
- LaTeX-inspired DSL for classical mechanics
- Lagrangian mechanics support
- Automatic Euler-Lagrange equation derivation
- Numerical simulation with SciPy
- 3D visualization with Matplotlib
- C++ code generation
- Energy conservation analysis
- Phase space visualization

### Features
- Simple pendulum, double pendulum examples
- Harmonic oscillator support
- Basic constraint handling
- CSV export

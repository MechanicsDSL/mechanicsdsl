#!/usr/bin/env python3
"""
MechanicsDSL Command-Line Interface

A CLI for compiling, running, and exporting physics simulations.

Usage:
    mechanicsdsl compile <input> --target <target> [--output <path>]
    mechanicsdsl run <input> [--t-span <start,end>] [--animate] [--output <path>]
    mechanicsdsl export <input> --format <format> [--output <path>]
    mechanicsdsl info
    mechanicsdsl validate <input>

Examples:
    mechanicsdsl compile pendulum.mdsl --target cpp --output build/
    mechanicsdsl run pendulum.mdsl --t-span 0,10 --animate
    mechanicsdsl export pendulum.mdsl --format json --output results/
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Tuple

# Version info
__version__ = "2.1.4"


def parse_t_span(t_span_str: str) -> Tuple[float, float]:
    """Parse t-span argument like '0,10' into (0.0, 10.0)."""
    try:
        parts = t_span_str.split(",")
        if len(parts) != 2:
            raise ValueError("t-span must be two comma-separated numbers")
        return float(parts[0]), float(parts[1])
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid t-span format: {e}")


def cmd_compile(args):
    """Compile DSL file to target language."""
    from mechanics_dsl import PhysicsCompiler

    # Read input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' not found", file=sys.stderr)
        return 1

    dsl_code = input_path.read_text(encoding="utf-8")

    # Compile
    compiler = PhysicsCompiler()
    result = compiler.compile_dsl(dsl_code)

    if not result.get("success", False):
        print(f"Compilation failed: {result.get('error', 'Unknown error')}", file=sys.stderr)
        return 1

    # Determine output path
    output_dir = Path(args.output) if args.output else Path(".")
    output_dir.mkdir(parents=True, exist_ok=True)

    base_name = input_path.stem
    target = args.target.lower()

    # Generate code for target.
    #
    # Values are (export target key, output filename). Dispatch goes through
    # PhysicsCompiler.export(), which is the single registry of code
    # generators; the compile_to_<lang> methods this table used to name do not
    # exist for anything but C++.
    target_methods = {
        "cpp": ("cpp", f"{base_name}.cpp"),
        "c++": ("cpp", f"{base_name}.cpp"),
        "cuda": ("cuda", f"{base_name}.cu"),
        "rust": ("rust", f"{base_name}.rs"),
        "julia": ("julia", f"{base_name}.jl"),
        "fortran": ("fortran", f"{base_name}.f90"),
        "matlab": ("matlab", f"{base_name}.m"),
        "javascript": ("javascript", f"{base_name}.js"),
        "js": ("javascript", f"{base_name}.js"),
        # WasmGenerator emits emscripten C (plus index.html / build.sh
        # alongside it), not .wat text. A non-".c" path would be treated as an
        # output *directory* and silently create one named "<base>.wat".
        "wasm": ("wasm", f"{base_name}_wasm.c"),
        "webassembly": ("wasm", f"{base_name}_wasm.c"),
        "python": ("python", f"{base_name}_sim.py"),
        "py": ("python", f"{base_name}_sim.py"),
        "arduino": ("arduino", f"{base_name}.ino"),
        "openmp": ("openmp", f"{base_name}_omp.cpp"),
        "arm": ("arm", f"{base_name}_arm.c"),
    }

    if target not in target_methods:
        print(f"Error: Unknown target '{target}'", file=sys.stderr)
        print(
            f"Available targets: {', '.join(sorted(set(t for t in target_methods.keys() if len(t) > 2)))}"  # noqa: E501
        )
        return 1

    export_target, default_filename = target_methods[target]
    output_file = output_dir / default_filename

    compiler.export(export_target, str(output_file))

    print(f"✓ Compiled to {output_file}")
    return 0


def cmd_run(args):
    """Run a simulation from DSL file."""

    from mechanics_dsl import PhysicsCompiler

    # tqdm is optional
    try:
        from tqdm import tqdm

        HAS_TQDM = True
    except ImportError:
        tqdm = None
        HAS_TQDM = False

    # Read input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' not found", file=sys.stderr)
        return 1

    dsl_code = input_path.read_text(encoding="utf-8")

    # Compile with optional progress bar
    if HAS_TQDM:
        with tqdm(
            total=3, desc="MechanicsDSL", bar_format="{desc}: {bar} {percentage:3.0f}%"
        ) as pbar:
            pbar.set_description("Compiling")
            compiler = PhysicsCompiler()
            result = compiler.compile_dsl(dsl_code)
            pbar.update(1)

            if not result.get("success", False):
                print(
                    f"Compilation failed: {result.get('error', 'Unknown error')}", file=sys.stderr
                )
                return 1

            # Parse t-span
            t_span = parse_t_span(args.t_span) if args.t_span else (0, 10)
            num_points = args.points

            pbar.set_description("Simulating")
            solution = compiler.simulate(t_span=t_span, num_points=num_points)
            pbar.update(1)

            pbar.set_description("Finalizing")
            pbar.update(1)
    else:
        # Fallback without tqdm
        print("Compiling...")
        compiler = PhysicsCompiler()
        result = compiler.compile_dsl(dsl_code)

        if not result.get("success", False):
            print(f"Compilation failed: {result.get('error', 'Unknown error')}", file=sys.stderr)
            return 1

        # Parse t-span
        t_span = parse_t_span(args.t_span) if args.t_span else (0, 10)
        num_points = args.points

        print("Simulating...")
        solution = compiler.simulate(t_span=t_span, num_points=num_points)

    print("✓ Simulation complete")
    print(f"  System: {result.get('system_name', 'unknown')}")
    print(f"  Time: [{t_span[0]}, {t_span[1]}]")
    print(f"  Points: {len(solution['t'])}")

    # Save output if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as JSON
        output_data = {
            "t": (
                solution["t"].tolist() if hasattr(solution["t"], "tolist") else list(solution["t"])
            ),
            "y": [yi.tolist() if hasattr(yi, "tolist") else list(yi) for yi in solution["y"]],
            "system": result.get("system_name", "unknown"),
            "coordinates": result.get("coordinates", []),
        }

        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

        print(f"✓ Results saved to {output_path}")

    # Animate if requested
    if args.animate:
        print("Starting animation...")
        compiler.animate(solution, show=True)

    return 0


def cmd_export(args):
    """Export simulation results to various formats."""
    import numpy as np

    from mechanics_dsl import PhysicsCompiler

    # Read input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' not found", file=sys.stderr)
        return 1

    dsl_code = input_path.read_text(encoding="utf-8")

    # Compile and simulate
    compiler = PhysicsCompiler()
    result = compiler.compile_dsl(dsl_code)

    if not result.get("success", False):
        print(f"Compilation failed: {result.get('error', 'Unknown error')}", file=sys.stderr)
        return 1

    t_span = parse_t_span(args.t_span) if args.t_span else (0, 10)
    solution = compiler.simulate(t_span=t_span, num_points=args.points)

    # Determine output path
    output_path = Path(args.output) if args.output else Path(f"{input_path.stem}_results")

    format_type = args.format.lower()

    # Row names for solution["y"]. The simulator returns the state interleaved
    # as [q1, q1_dot, q2, q2_dot, ...]; never label it from the coordinate
    # names alone (that shifted every label after the first for multi-DOF).
    coords = list(result.get("coordinates", []))
    state_names = list(solution.get("state_vars") or
                       [name for q in coords for name in (q, f"{q}_dot")])
    if len(state_names) != len(solution["y"]):
        state_names = [f"y{i}" for i in range(len(solution["y"]))]

    if format_type == "json":
        output_file = output_path.with_suffix(".json")
        output_data = {
            "t": (
                solution["t"].tolist() if hasattr(solution["t"], "tolist") else list(solution["t"])
            ),
            "y": [yi.tolist() if hasattr(yi, "tolist") else list(yi) for yi in solution["y"]],
            "system": result.get("system_name", "unknown"),
            "coordinates": result.get("coordinates", []),
            "state_vars": state_names,
        }
        with open(output_file, "w") as f:
            json.dump(output_data, f, indent=2)

    elif format_type == "csv":
        output_file = output_path.with_suffix(".csv")
        with open(output_file, "w") as f:
            # Header: one name per row of solution["y"]
            header = ["t"] + state_names
            f.write(",".join(header) + "\n")

            # Data
            for i, t in enumerate(solution["t"]):
                row = [str(t)] + [str(solution["y"][j][i]) for j in range(len(solution["y"]))]
                f.write(",".join(row) + "\n")

    elif format_type == "numpy" or format_type == "npz":
        output_file = output_path.with_suffix(".npz")
        np.savez(output_file, t=solution["t"], y=np.array(solution["y"]))

    else:
        print(f"Error: Unknown format '{format_type}'", file=sys.stderr)
        print("Available formats: json, csv, numpy")
        return 1

    print(f"✓ Exported to {output_file}")
    return 0


def cmd_shape(args):
    """Design an input shaper that moves a machine without leaving it swinging."""
    from mechanics_dsl import PhysicsCompiler
    from mechanics_dsl.control import SwayModel

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' not found", file=sys.stderr)
        return 1

    compiler = PhysicsCompiler()
    result = compiler.compile_dsl(input_path.read_text(encoding="utf-8"), closed_form=False)
    if not result.get("success", False):
        print(f"Compilation failed: {result.get('error', 'Unknown error')}", file=sys.stderr)
        return 1

    try:
        position = {}
        for item in args.at or []:
            name, _, value = item.partition("=")
            if not value:
                raise ValueError(f"--at expects name=value, not '{item}'")
            position[name.strip()] = float(value)
        model = SwayModel(compiler, args.drive, position)
        shaper = model.shaper(args.kind, damping=args.damping)
        code = shaper.to_c(args.dt, args.name)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print("Sway:")
    for mode in model.modes:
        used = any(abs(mode.frequency - m.frequency) < 1e-12 for m in shaper.modes)
        print(
            f"  {mode.frequency:8.4g} Hz  damping {mode.damping:.3g}  "
            f"share {mode.share:.3g}{'' if used else '  (ignored)'}"
        )
    low, high = shaper.frequency_band()
    print(f"Shaper: {shaper.kind.upper()}, adds {shaper.duration:.3g} s to each move")
    print(f"Works while the slowest true frequency is between {low:.3g} and {high:.3g} Hz")

    output = Path(args.output) if args.output else Path(f"{input_path.stem}_shaper.h")
    output.write_text(code, encoding="utf-8")
    print(f"Wrote {output}")
    return 0


def cmd_validate(args):
    """Validate a DSL file without running simulation."""
    from mechanics_dsl import PhysicsCompiler

    # Read input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' not found", file=sys.stderr)
        return 1

    dsl_code = input_path.read_text(encoding="utf-8")

    # Compile
    compiler = PhysicsCompiler()
    result = compiler.compile_dsl(dsl_code)

    if result.get("success", False):
        print(f"✓ Valid DSL file: {args.input}")
        print(f"  System: {result.get('system_name', 'unknown')}")
        print(f"  Coordinates: {', '.join(result.get('coordinates', []))}")
        print(f"  Parameters: {len(result.get('parameters', {}))}")

        # Check for conservation laws
        if "conserved_quantities" in result:
            print(f"  Conserved quantities: {len(result['conserved_quantities'])}")
            for cq in result["conserved_quantities"]:
                print(f"    - {cq}")

        return 0
    else:
        print(f"✗ Invalid DSL file: {args.input}", file=sys.stderr)
        print(f"  Error: {result.get('error', 'Unknown error')}", file=sys.stderr)

        # Print location if available
        if "line" in result:
            print(f"  Line: {result['line']}", file=sys.stderr)

        return 1


def cmd_info(args):
    """Show version and system information."""
    print(f"MechanicsDSL v{__version__}")
    print()
    print("Physics Domains:")
    print("  ✓ Classical Mechanics (17 modules)")
    print("  ✓ Quantum Mechanics")
    print("  ✓ Electromagnetism")
    print("  ✓ Special Relativity")
    print("  ✓ General Relativity")
    print("  ✓ Fluid Dynamics (SPH)")
    print("  ✓ Statistical Mechanics")
    print("  ✓ Thermodynamics")
    print("  ✓ Orbital Mechanics")
    print()
    print("Code Generation Targets:")
    print("  C++, CUDA, Rust, Julia, Fortran, MATLAB,")
    print("  JavaScript, WebAssembly, Python, Arduino, OpenMP")
    print()
    print("Documentation: https://mechanicsdsl.readthedocs.io")
    print("GitHub: https://github.com/MechanicsDSL/mechanicsdsl")
    print()

    # Check optional dependencies
    print("Optional Features:")

    try:
        import jax

        print(f"  ✓ JAX backend available (v{jax.__version__})")
    except ImportError:
        print("  ✗ JAX backend not installed (pip install mechanicsdsl-core[jax])")

    try:
        import numba

        print(f"  ✓ Numba JIT available (v{numba.__version__})")
    except ImportError:
        print("  ✗ Numba not installed")

    try:
        pass

        print("  ✓ FastAPI server available")
    except ImportError:
        print("  ✗ FastAPI server not installed (pip install mechanicsdsl-core[server])")

    return 0


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="mechanicsdsl",
        description="MechanicsDSL - A domain-specific language for computational physics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  mechanicsdsl compile pendulum.mdsl --target cpp
  mechanicsdsl run pendulum.mdsl --t-span 0,20 --animate
  mechanicsdsl export system.mdsl --format csv --output results.csv
  mechanicsdsl validate mystery.mdsl
  mechanicsdsl info
        """,
    )

    parser.add_argument("--version", "-v", action="version", version=f"MechanicsDSL {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # compile command
    compile_parser = subparsers.add_parser("compile", help="Compile DSL to target language")
    compile_parser.add_argument("input", help="Input DSL file (.mdsl)")
    compile_parser.add_argument(
        "--target", "-t", required=True, help="Target language (cpp, cuda, rust, julia, etc.)"
    )
    compile_parser.add_argument("--output", "-o", help="Output directory or file")

    # run command
    run_parser = subparsers.add_parser("run", help="Run a simulation")
    run_parser.add_argument("input", help="Input DSL file (.mdsl)")
    run_parser.add_argument("--t-span", help="Time span as start,end (default: 0,10)")
    run_parser.add_argument(
        "--points", "-n", type=int, default=1000, help="Number of time points (default: 1000)"
    )
    run_parser.add_argument("--animate", "-a", action="store_true", help="Show animation")
    run_parser.add_argument("--output", "-o", help="Save results to JSON file")

    # export command
    export_parser = subparsers.add_parser("export", help="Export simulation results")
    export_parser.add_argument("input", help="Input DSL file (.mdsl)")
    export_parser.add_argument(
        "--format", "-f", required=True, help="Output format (json, csv, numpy)"
    )
    export_parser.add_argument("--output", "-o", help="Output file path")
    export_parser.add_argument("--t-span", help="Time span as start,end (default: 0,10)")
    export_parser.add_argument(
        "--points", "-n", type=int, default=1000, help="Number of time points (default: 1000)"
    )

    # shape command
    shape_parser = subparsers.add_parser(
        "shape", help="Move a machine without leaving it swinging (input shaping)"
    )
    shape_parser.add_argument("input", help="Input DSL file (.mdsl)")
    shape_parser.add_argument(
        "--drive", "-d", required=True, action="append", help="Driven coordinate (repeatable)"
    )
    shape_parser.add_argument(
        "--at", action="append", metavar="NAME=VALUE", help="Resting position (repeatable)"
    )
    shape_parser.add_argument(
        "--kind", choices=["zv", "zvd", "zvdd"], default="zvd", help="Shaper (default: zvd)"
    )
    shape_parser.add_argument(
        "--damping", type=float, help="Measured damping ratio, in place of the model's"
    )
    shape_parser.add_argument(
        "--dt", type=float, default=0.01, help="Controller period in seconds (default: 0.01)"
    )
    shape_parser.add_argument("--name", default="shaper", help="Name used in the C code")
    shape_parser.add_argument("--output", "-o", help="Output header file")

    # validate command
    validate_parser = subparsers.add_parser("validate", help="Validate a DSL file")
    validate_parser.add_argument("input", help="Input DSL file (.mdsl)")

    # info command
    info_parser = subparsers.add_parser("info", help="Show version and system info")  # noqa: F841

    # repl command
    repl_parser = subparsers.add_parser("repl", help="Start interactive REPL")  # noqa: F841

    # presets command
    presets_parser = subparsers.add_parser("presets", help="List available presets")  # noqa: F841

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    # Dispatch to appropriate command handler
    commands = {
        "compile": cmd_compile,
        "run": cmd_run,
        "export": cmd_export,
        "shape": cmd_shape,
        "validate": cmd_validate,
        "info": cmd_info,
        "repl": cmd_repl,
        "presets": cmd_presets,
    }

    handler = commands.get(args.command)
    if handler:
        try:
            return handler(args)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            if os.environ.get("MECHANICSDSL_DEBUG"):
                raise
            return 1
    else:
        parser.print_help()
        return 1


def cmd_repl(args):
    """Start interactive REPL."""
    try:
        from .repl import run_repl

        run_repl()
        return 0
    except ImportError as e:
        print(f"REPL not available: {e}", file=sys.stderr)
        return 1


def cmd_presets(args):
    """List available presets."""
    try:
        from .presets import PRESETS

        print("Available presets:")
        print()
        for name in sorted(set(PRESETS.keys())):
            # Get first line of preset as description
            first_line = PRESETS[name].strip().split("\n")[0]
            print(f"  {name:20s} {first_line}")
        print()
        print("Use: mechanicsdsl repl, then :preset <name>")
        return 0
    except ImportError as e:
        print(f"Presets not available: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

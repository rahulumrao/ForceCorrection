#!/usr/bin/env python3
"""
CheckAlignment.py — Verify (or auto-detect) the frame offset between a
trajectory and PLUMED's cv_force/cv_derivs, without relying on any
"time=" comment field.

Why this exists
----------------
ForceCorrector.py normally aligns the trajectory to cv_force/cv_derivs
by matching the "time = ..." value in each file's comment line
(align_by_time()). That works well for CP2K + PLUMED, but it's a fragile
assumption in general: not every MD engine writes a parseable time field,
and even CP2K's own combined-extxyz export once used a differently-named
field (time_fs= instead of time=) that silently broke that matching --
see MATH.md and this project's whole debugging history
for what that cost.

This module checks alignment a different way, using data every PLUMED
run already has and that has nothing to do with timestamps: PLUMED logs
each CV's actual VALUE per step to a COLVAR file (PRINT ARG=* FILE=COLVAR).
Given a CV's atom indices and type (distance / angle / torsion), that same
value can be recomputed directly from the trajectory's raw atomic
positions with a standard geometry formula. If a trajectory frame and a
COLVAR row are correctly paired, the recomputed value and the logged value
must agree to floating-point precision -- if they're off by one frame (or
any other offset), they won't, usually by a large, obvious margin, because
CVs change meaningfully from step to step.

So: recompute the CV value at several trajectory frames for a range of
candidate offsets against COLVAR, and see which offset actually matches.
This works for any MD engine, any trajectory format, with no time field
required anywhere -- only positions, the CV's atom indices and type, and
a COLVAR file.

Supported CV types: distance (2 atoms), angle (3 atoms), torsion (4 atoms).
Same scope as ForceCorrector.py's bias-derivative fix -- see that
file's docstring for why (chain-style geometric CVs only).

Usage
-----
    python CheckAlignment.py --pos btd-pos-1.xyz --colvar COLVAR \\
        --cv-name t --cv-atoms 1,2,3,4

    # Explicit CV type, if you don't want it inferred from atom count:
    python CheckAlignment.py --pos btd-pos-1.xyz --colvar COLVAR \\
        --cv-name t --cv-atoms 1,2,3,4 --cv-type torsion
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

logger = logging.getLogger("CheckAlignment")

CANDIDATE_OFFSETS = range(-5, 6)   # trajectory_frame_index = colvar_row_index + offset


# ──────────────────────────────────────────────────────────────────
# Geometry: recompute a CV value directly from atomic positions,
# using ASE's own distance/angle/dihedral (already a hard dependency
# of this toolchain, well-tested, and -- unlike a hand-rolled formula
# -- supports mic=True for a CV whose atoms straddle a periodic
# boundary, which a plain difference-vector formula would get wrong).
# ──────────────────────────────────────────────────────────────────

def infer_cv_type(num_atoms: int) -> str:
    """Map atom count to CV type, for the chain-style CVs this supports."""
    if num_atoms == 2:
        return "distance"
    if num_atoms == 3:
        return "angle"
    if num_atoms == 4:
        return "torsion"
    raise ValueError(
        f"Can't infer CV type from {num_atoms} atoms (only 2/3/4 -> "
        f"distance/angle/torsion are supported). Pass --cv-type explicitly."
    )


def _make_atoms(atom_positions: np.ndarray, cell=None) -> tuple[Atoms, bool]:
    """
    Wrap positions in an ASE Atoms object. With a (3, 3) cell, the box is
    periodic and callers must use mic=True -- PLUMED applies minimum-image
    PBC to every CV, so a CV whose atoms straddle a box face would
    otherwise come out wrong by roughly one box length.
    """
    if cell is None:
        return Atoms(positions=atom_positions), False
    return Atoms(positions=atom_positions, cell=cell, pbc=True), True


def compute_distance(atom_positions: np.ndarray, cell=None) -> float:
    """atom_positions: (2, 3) array, atoms in ATOMS= order."""
    atoms, mic = _make_atoms(atom_positions, cell)
    return float(atoms.get_distance(0, 1, mic=mic))


def compute_angle(atom_positions: np.ndarray, cell=None) -> float:
    """
    atom_positions: (3, 3) array, atoms in ATOMS= order. Angle at the
    middle (second-listed) atom, in radians -- matches PLUMED's ANGLE.

    ASE's get_angle() returns degrees in [0, 180], same range PLUMED
    uses (arccos always gives a non-negative angle), so this only needs
    a unit conversion -- verified against real COLVAR data.
    """
    atoms, mic = _make_atoms(atom_positions, cell)
    degrees = atoms.get_angle(0, 1, 2, mic=mic)
    return float(np.radians(degrees))


def compute_torsion(atom_positions: np.ndarray, cell=None) -> float:
    """
    atom_positions: (4, 3) array, atoms in ATOMS= order. Dihedral angle
    in radians (-pi, pi], matches PLUMED's TORSION.

    ASE's get_dihedral() returns degrees in [0, 360), so this wraps to
    (-180, 180] before converting to radians -- verified against real
    COLVAR data to match PLUMED's own convention exactly, atom order
    and sign included (unlike a hand-rolled atan2 formula, which turned
    out to need an extra sign flip to agree with PLUMED -- see git
    history / MATH.md for that lesson).
    """
    atoms, mic = _make_atoms(atom_positions, cell)
    degrees = atoms.get_dihedral(0, 1, 2, 3, mic=mic)
    wrapped_degrees = ((degrees + 180) % 360) - 180
    return float(np.radians(wrapped_degrees))


def compute_cv_value(cv_type: str, atom_positions: np.ndarray, cell=None) -> float:
    """
    Dispatch to the right geometry formula. Angles are in radians.
    cell: optional (3, 3) box; if given, minimum-image PBC is applied.
    """
    if cv_type == "distance":
        return compute_distance(atom_positions, cell)
    if cv_type == "angle":
        return compute_angle(atom_positions, cell)
    if cv_type == "torsion":
        return compute_torsion(atom_positions, cell)
    raise ValueError(f"Unsupported cv_type '{cv_type}' (must be distance/angle/torsion)")


def angle_difference(a: float, b: float) -> float:
    """|a - b|, wrapped to account for the -pi/+pi periodicity of angle/torsion."""
    diff = a - b
    return abs((diff + np.pi) % (2 * np.pi) - np.pi)


# ──────────────────────────────────────────────────────────────────
# COLVAR reader
# ──────────────────────────────────────────────────────────────────

def parse_colvar(colvar_path: str) -> tuple[list[str], np.ndarray]:
    """
    Read a PLUMED COLVAR file (from PRINT ARG=* FILE=COLVAR).

    Returns
    -------
    field_names : list of str
        Column names from the "#! FIELDS" header, excluding "time".
    values : ndarray, shape (nrows, len(field_names))
    """
    field_names = None
    rows = []

    with open(colvar_path) as f:
        for line in f:
            stripped_line = line.strip()
            if stripped_line.startswith("#! FIELDS"):
                field_names = stripped_line.split()[2:]   # drop "#!", "FIELDS", "time"
                continue
            if not stripped_line or stripped_line.startswith("#") or stripped_line.startswith("@"):
                continue
            rows.append([float(x) for x in stripped_line.split()])

    if field_names is None:
        raise ValueError(f"{colvar_path}: no '#! FIELDS' header found")
    if not rows:
        raise ValueError(f"{colvar_path}: no data rows found")

    values = np.array(rows)
    return field_names, values


# ──────────────────────────────────────────────────────────────────
# Offset detection
# ──────────────────────────────────────────────────────────────────

def calibrate_frame_offset(
    trajectory_positions: np.ndarray,
    cv_atom_indices_0based: list[int],
    cv_type: str,
    colvar_values_for_cv: np.ndarray,
    candidate_offsets=CANDIDATE_OFFSETS,
    cells=None,
) -> dict:
    """
    Recompute a CV's value from trajectory positions at every candidate
    offset and see which one matches PLUMED's own logged COLVAR values.

    Parameters
    ----------
    trajectory_positions : ndarray, shape (num_trajectory_frames, natoms, 3)
    cv_atom_indices_0based : list of int
        This CV's atom indices into trajectory_positions' atom axis.
    cv_type : str
        "distance", "angle", or "torsion".
    colvar_values_for_cv : ndarray, shape (num_colvar_rows,)
        This CV's logged values from COLVAR.
    candidate_offsets : iterable of int
        Offsets to try, where trajectory_frame_index = colvar_row_index + offset.
    cells : ndarray, shape (3, 3) or (num_trajectory_frames, 3, 3), optional
        Simulation box. If given, CVs are recomputed with minimum-image
        PBC (as PLUMED does); if None, no PBC is applied.

    Returns
    -------
    dict with:
        optimal_offset       : int
        max_residual          : float, the winning offset's largest
                                 |recomputed - logged| (radians for
                                 angle/torsion, length unit for distance)
        residual_statistics   : list of (offset, max_residual, mean_residual),
                                 sorted by max_residual ascending
        offset_confirmed      : bool -- True if optimal_offset is
                                 convincingly better than every other
                                 candidate (see the margin check below)
    """
    periodic_quantity = cv_type in ("angle", "torsion")
    num_trajectory_frames = trajectory_positions.shape[0]
    num_colvar_rows = colvar_values_for_cv.shape[0]
    if cells is not None:
        cells = np.asarray(cells, dtype=float)
        if cells.shape == (3, 3):
            cells = np.broadcast_to(cells, (num_trajectory_frames, 3, 3))

    residual_statistics = []
    for candidate_offset in candidate_offsets:
        residuals = []
        for colvar_row_index in range(num_colvar_rows):
            trajectory_frame_index = colvar_row_index + candidate_offset
            if trajectory_frame_index < 0 or trajectory_frame_index >= num_trajectory_frames:
                continue
            atom_positions = trajectory_positions[trajectory_frame_index][cv_atom_indices_0based]
            frame_cell = None if cells is None else cells[trajectory_frame_index]
            recomputed_value = compute_cv_value(cv_type, atom_positions, frame_cell)
            logged_value = colvar_values_for_cv[colvar_row_index]
            if periodic_quantity:
                residuals.append(angle_difference(recomputed_value, logged_value))
            else:
                residuals.append(abs(recomputed_value - logged_value))

        if not residuals:
            continue
        residuals = np.array(residuals)
        residual_statistics.append((candidate_offset, float(residuals.max()), float(residuals.mean())))

    if not residual_statistics:
        raise ValueError("No candidate offset overlapped the trajectory and COLVAR at all")

    residual_statistics.sort(key=lambda entry: entry[1])
    optimal_offset, max_residual, _ = residual_statistics[0]

    # Confirmed only if the optimal offset is clearly, not marginally,
    # better than the runner-up -- a real match is exact to float
    # precision, a wrong one is off by an amount comparable to how much
    # the CV moves between steps, so the gap should be large (using 100x
    # here since correct matches in practice land near 1e-6, wrong ones
    # near 1e-1 or worse).
    runner_up_max_residual = residual_statistics[1][1] if len(residual_statistics) > 1 else float("inf")
    offset_confirmed = max_residual < 1e-4 and runner_up_max_residual > 100 * max(max_residual, 1e-12)

    # A short, human-readable classification of *why* it wasn't confirmed --
    # printed by resolve_frame_offset() and used in ForceCorrector's
    # error message, so a failure says something actionable instead of
    # just "not confirmed".
    diagnosis = None
    if not offset_confirmed:
        all_max_residuals = [entry[1] for entry in residual_statistics]
        spread_ratio = max(all_max_residuals) / max(min(all_max_residuals), 1e-12)
        if spread_ratio < 3:
            diagnosis = (
                "every candidate offset disagrees about equally badly -- no "
                "shift makes it fit. That pattern means the atom indices "
                "almost certainly don't belong to this CV at all (wrong "
                "atoms, e.g. copied from a different CV's ATOMS= list), not "
                "a frame-alignment problem"
            )
        else:
            diagnosis = (
                "one offset was somewhat better than the rest but not "
                "convincingly -- likely real position/SCF noise, or this "
                "CV barely moves frame-to-frame to discriminate cleanly, "
                "rather than wrong atoms"
            )

    return {
        "optimal_offset": optimal_offset,
        "max_residual": max_residual,
        "residual_statistics": residual_statistics,
        "offset_confirmed": offset_confirmed,
        "diagnosis": diagnosis,
    }


# ──────────────────────────────────────────────────────────────────
# Position reader
# ──────────────────────────────────────────────────────────────────

def read_positions_only(xyz_path: str) -> np.ndarray:
    """Read just the positions from a multi-frame XYZ file, ignoring everything else."""
    frames = read(str(xyz_path), index=":", format="xyz")
    return np.array([frame.get_positions() for frame in frames])


def default_colvar_path(cv_force_file: str) -> Optional[str]:
    """COLVAR conventionally lives next to cv_force/cv_derivs in these projects."""
    candidate = Path(cv_force_file).parent / "COLVAR"
    return str(candidate) if candidate.exists() else None


# ──────────────────────────────────────────────────────────────────
# Shared offset resolution -- one frame offset for a whole set of CVs
# ──────────────────────────────────────────────────────────────────

def resolve_frame_offset(cv_specs, positions: np.ndarray, colvar_file: str, cells=None) -> tuple[int, bool]:
    """
    Determine the frame offset between `positions` and a COLVAR file for
    a set of CVs, by calling calibrate_frame_offset() once per CV and
    requiring the confirmed ones to agree. This is the shared entry point
    other tools (SanityCheck.py, ForceCorrector.py's --in-extxyz mode)
    should use, rather than re-implementing the per-CV loop.

    Parameters
    ----------
    cv_specs : list of objects with .name (str), .num_atoms (int), and
        .atom_indices (list of int, 1-based) -- e.g. utils.CVSpec. Not
        type-checked; anything with those three attributes works.
    positions : ndarray, shape (nframes, natoms, 3)
    colvar_file : str
    cells : ndarray, shape (3, 3) or (nframes, 3, 3), optional
        Simulation box per frame. Pass it whenever the system is periodic,
        so CVs are recomputed with minimum-image PBC like PLUMED does.

    Returns
    -------
    offset : int
        trajectory_frame_index = colvar_row_index + offset. 0 if no CV
        could be independently verified.
    confirmed : bool
    """
    field_names, colvar_values = parse_colvar(colvar_file)

    logger.info("--- Frame alignment (recompute each CV from positions, check against COLVAR) ---")

    confirmed_offsets = []
    for cv in cv_specs:
        try:
            cv_type = infer_cv_type(cv.num_atoms)
        except ValueError as error:
            logger.info(f"  CV '{cv.name}': skipped ({error})")
            continue
        if cv.name not in field_names:
            logger.info(f"  CV '{cv.name}': skipped (not found in COLVAR FIELDS: {field_names})")
            continue

        atom_indices_0based = [a - 1 for a in cv.atom_indices]
        colvar_values_for_cv = colvar_values[:, field_names.index(cv.name)]
        result = calibrate_frame_offset(
            positions, atom_indices_0based, cv_type, colvar_values_for_cv, cells=cells,
        )

        status = "CONFIRMED" if result["offset_confirmed"] else "NOT CONFIRMED"
        logger.info(
            f"  CV '{cv.name}' ({cv_type}, atoms 1-based: {cv.atom_indices}): "
            f"offset={result['optimal_offset']:+d}, "
            f"max_residual={result['max_residual']:.2e}  [{status}]"
        )
        if result["diagnosis"]:
            logger.info(f"    -> {result['diagnosis']}")
        if result["offset_confirmed"]:
            confirmed_offsets.append(result["optimal_offset"])

    if not confirmed_offsets:
        logger.info(
            "  No CV could be independently verified -- see the per-CV "
            "diagnosis above for the likely cause. Most often this means "
            "the atom indices given for a CV don't match that CV's real "
            "ATOMS= definition in plumed.dat (e.g. copied from a different "
            "CV by mistake)."
        )
        return 0, False

    if len(set(confirmed_offsets)) > 1:
        logger.warning(
            f"  CVs disagree on frame offset: {confirmed_offsets}. "
            f"Using {confirmed_offsets[0]}, but this needs manual investigation."
        )

    return confirmed_offsets[0], True


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the frame offset between a trajectory and PLUMED's "
            "cv_force/cv_derivs, by recomputing a CV's value from raw "
            "positions and comparing it to PLUMED's own COLVAR log -- "
            "no 'time=' field needed anywhere."
        ),
    )
    parser.add_argument("--pos", required=True, help="Trajectory XYZ file (positions)")
    parser.add_argument("--colvar", required=True, help="PLUMED COLVAR file")
    parser.add_argument("--cv-name", required=True, help="CV's column name in COLVAR (e.g. 't', 'gamma')")
    parser.add_argument("--cv-atoms", required=True, help="Comma-separated 1-based atom indices, e.g. 1,2,3,4")
    parser.add_argument(
        "--cv-type", choices=["distance", "angle", "torsion"], default=None,
        help="CV type; inferred from atom count if not given (2/3/4 -> distance/angle/torsion)",
    )
    return parser


def main():
    args = build_parser().parse_args()

    atom_indices_1based = [int(x) for x in args.cv_atoms.split(",")]
    atom_indices_0based = [a - 1 for a in atom_indices_1based]
    cv_type = args.cv_type or infer_cv_type(len(atom_indices_1based))

    print(f"Reading positions: {args.pos}")
    trajectory_positions = read_positions_only(args.pos)
    print(f"  {trajectory_positions.shape[0]} frames, {trajectory_positions.shape[1]} atoms")

    print(f"Reading COLVAR: {args.colvar}")
    field_names, colvar_values = parse_colvar(args.colvar)
    if args.cv_name not in field_names:
        sys.exit(f"Error: '{args.cv_name}' not found in COLVAR FIELDS: {field_names}")
    cv_column = field_names.index(args.cv_name)
    colvar_values_for_cv = colvar_values[:, cv_column]
    print(f"  {colvar_values.shape[0]} rows, CV '{args.cv_name}' is column {cv_column}")

    print(f"\nCV type: {cv_type}  (atoms 1-based: {atom_indices_1based})")
    print(f"Trying offsets {list(CANDIDATE_OFFSETS)} "
          f"(trajectory_frame_index = colvar_row_index + offset)...\n")

    result = calibrate_frame_offset(
        trajectory_positions, atom_indices_0based, cv_type, colvar_values_for_cv,
    )

    unit = "eV/A-equivalent length unit" if cv_type == "distance" else "radians"
    print(f"{'offset':>8} {'max error':>14} {'mean error':>14}   ({unit})")
    for candidate_offset, max_residual, mean_residual in result["residual_statistics"]:
        marker = "  <-- best" if candidate_offset == result["optimal_offset"] else ""
        print(f"{candidate_offset:>8} {max_residual:>14.6e} {mean_residual:>14.6e}{marker}")

    print()
    if result["offset_confirmed"]:
        print(f"CONFIDENT: trajectory_frame_index = colvar_row_index + {result['optimal_offset']}")
        sys.exit(0)
    else:
        print(f"NOT CONFIDENT: {result['diagnosis']}")
        print(f"  atoms tried (1-based): {atom_indices_1based}")
        sys.exit(1)


if __name__ == "__main__":
    main()

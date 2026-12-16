#!/usr/bin/env python3
"""
ForceCorrector.py — recover physical forces from a PLUMED-biased MD run.

    F_physical = F_total - F_bias,    F_bias_i = sum_k f_k * (ds_k/dR_i)

f_k (DUMPFORCES) and ds_k/dR_i (DUMPDERIVATIVES) come from PLUMED. For
chain CVs (DISTANCE/ANGLE/TORSION), DUMPDERIVATIVES writes one row per
internal "slot" with interior atoms duplicated, not one row per atom --
read_cv_derivs() undoes that via n_slots()/slots_to_atoms(). Full
derivation: MATH.md. COORDINATION/RMSD/PATH CVs are out
of scope.

Two input modes:
  --frc (+ optional --pos/--cell-file)  native CP2K files, frames aligned
      to cv_force/cv_derivs by matching real "time=" values
      (utils.align_frames()).
  --in-extxyz  a single combined extxyz (positions+forces+energy,
      optionally lattice), from any DFT/MD engine -- since such a file
      can't be assumed to carry a trustworthy/comparable time field
      (see CheckAlignment.py), frames are instead aligned by recomputing
      each CV from its own positions and matching PLUMED's COLVAR log
      (CheckAlignment.resolve_frame_offset()).

I/O, config, and CLI live in utils.py; this module holds only the
bias-correction math and main() -- run with -h for CLI usage.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from src.ComputeBias import (
    compute_bias_forces,
    remove_bias,
    correction_summary,
)
from src.utils import (
    CVSpec,
    HARTREE_TO_EV,
    align_frames,
    build_parser,
    config_from_args,
    load_yaml,
    read_cell,
    read_cv_forces,
    read_extxyz,
    read_xyz,
    select_frames,
    write_extxyz,
    write_xyz,
)
from utils.CheckAlignment import default_colvar_path, resolve_frame_offset

logger = logging.getLogger("ForceCorrector")


# ──────────────────────────────────────────────────────────────────────
# PLUMED slot combination — the core physics fix (MATH.md §4)
# ──────────────────────────────────────────────────────────────────────

def n_slots(n_atoms: int) -> int:
    """
    2*(n_atoms-1): DUMPDERIVATIVES slot count for an N-atom chain CV.

    PLUMED evaluates chain CVs (DISTANCE/ANGLE/TORSION) as N-1 connecting
    vectors, duplicating every interior atom to fit its "one derivative
    per requested atom" machinery (TORSION a,b,c,d -> internal a,b,b,c,c,d).
    N=2 (plain bond) has no interior atom, so this is the trivial 2.
    """
    if n_atoms < 2:
        raise ValueError(f"A geometric CV needs at least 2 atoms, got {n_atoms}")
    return 2 * (n_atoms - 1)


def slots_to_atoms(slots: np.ndarray) -> np.ndarray:
    """
    Sum PLUMED's duplicated interior-atom slots into one derivative per
    real atom (undoes n_slots()'s duplication):

        atom_1 = slot_0
        atom_k = slot_(2k-3) + slot_(2k-2)   for interior k
        atom_N = slot_(2N-3)

    slots: (nframes, n_slots, 3) -> (nframes, n_atoms, 3)
    """
    nframes, nslots, _ = slots.shape
    natoms = nslots // 2 + 1

    atoms = np.zeros((nframes, natoms, 3))
    atoms[:, 0, :] = slots[:, 0, :]
    for k in range(1, natoms - 1):
        atoms[:, k, :] = slots[:, 2 * k - 1, :] + slots[:, 2 * k, :]
    atoms[:, -1, :] = slots[:, -1, :]

    return atoms


def read_cv_derivs(
    filename: str,
    cv_specs: list[CVSpec],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Parse PLUMED DUMPDERIVATIVES (``time slot cv1 cv2 ...``) into
    per-atom derivatives per CV, via slots_to_atoms(). Columns beyond a
    CV's own atoms are cell/box derivatives PLUMED tracks internally,
    and are not read.

    Returns frame_times (nframes,) and one (nframes, n_atoms_k, 3) array
    per CV, atoms in the same order as that CV's ATOMS= list.
    """
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(
            f"PLUMED derivatives file not found: {filename}"
        )

    ncvs = len(cv_specs)

    # First pass: group rows by time -> {slot: [cv1_value, cv2_value, ...]}
    frames: list[dict[int, list[float]]] = []
    times: list[float] = []
    t_cur: Optional[float] = None
    frame: dict[int, list[float]] = {}
    ncols = 0

    with open(filename) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("@"):
                continue

            cols = line.split()
            t = float(cols[0])
            slot = int(cols[1])
            vals = [float(c) for c in cols[2:]]

            if len(vals) != ncvs:
                raise ValueError(
                    f"{filename}: at time={t}, parameter={slot}: "
                    f"expected {ncvs} CV columns but got {len(vals)}. "
                    f"Check that --cv-atoms has the right number of entries."
                )

            if t_cur is None:
                t_cur = t

            # New timestamp seen -> current frame is done, flush it.
            if t != t_cur:
                ncols = len(frame)
                times.append(t_cur)
                frames.append(frame)
                frame = {}
                t_cur = t

            frame[slot] = vals

    if frame:
        ncols = len(frame)
        times.append(t_cur)
        frames.append(frame)

    if not times:
        raise ValueError(f"No derivative frames found in {filename}")

    nframes = len(times)

    # Second pass: pull each CV's raw slots out of every frame and combine.
    derivs: list[np.ndarray] = []

    for i, cv in enumerate(cv_specs):
        nslots_cv = n_slots(cv.num_atoms)
        ncols_cv = 3 * nslots_cv
        slots = np.zeros((nframes, nslots_cv, 3))

        for f_idx, frame in enumerate(frames):
            for col in range(ncols_cv):
                if col not in frame:
                    raise ValueError(
                        f"{filename}: at time={times[f_idx]}, "
                        f"missing parameter {col} for CV '{cv.name}'. "
                        f"Expected parameters 0..{ncols_cv - 1} for "
                        f"{cv.num_atoms} atoms ({nslots_cv} internal slots)."
                    )
                slot = col // 3
                xyz = col % 3
                slots[f_idx, slot, xyz] = frame[col][i]

        derivs.append(slots_to_atoms(slots))

    # Everything beyond the largest CV's own atomic columns is box/cell
    # derivative data that this tool doesn't need -- just report the count.
    max_cols = max(3 * n_slots(cv.num_atoms) for cv in cv_specs)
    ncell = ncols - max_cols

    logger.info(
        f"Read {nframes} derivative frames x {ncvs} CVs from {filename} "
        f"({ncols} params/frame: {max_cols} atomic + "
        f"{max(0, ncell)} cell ignored)"
    )

    return np.array(times), derivs


# ──────────────────────────────────────────────────────────────────────
# Bias force construction (delegates to ComputeBias)
# ──────────────────────────────────────────────────────────────────────

def total_bias(
    cv_specs: list[CVSpec],
    fcv_all: np.ndarray,
    dsdr_list: list[np.ndarray],
    natoms_total: int,
) -> np.ndarray:
    """1-based CVSpec atom indices -> 0-based, then compute_bias_forces()."""
    atom_idx = [[a - 1 for a in cv.atom_indices] for cv in cv_specs]
    return compute_bias_forces(
        f_cv=fcv_all,
        ds_dR_list=dsdr_list,
        atom_indices_list=atom_idx,
        natoms_total=natoms_total,
    )


# ──────────────────────────────────────────────────────────────────────
# Input loading -- one function per input mode, both returning
# (symbols, aligned_dict, energy_already_ev) so main() can treat the
# rest of the pipeline identically regardless of which mode was used.
# ──────────────────────────────────────────────────────────────────────

def load_native(
    cfg,
    force_times: np.ndarray,
    deriv_times: np.ndarray,
    forces_all: np.ndarray,
    derivs_per_cv: list[np.ndarray],
) -> tuple[list[str], dict, bool]:
    """
    Input mode 1 (default): native CP2K --frc (+ optional --pos/
    --cell-file). Frames matched to cv_force/cv_derivs by real "time="
    value (align_frames()). Energies (if --pos given) are in Hartree,
    not yet converted.
    """
    frc_times, symbols, f_total, _ = read_xyz(cfg.frc_file, extract_energy=False)

    pos_times = pos_data = pos_energies = None
    if cfg.pos_file:
        pos_times, pos_symbols, pos_data, pos_energies = read_xyz(
            cfg.pos_file, extract_energy=True
        )
        if pos_symbols != symbols:
            raise ValueError(
                f"Atom symbols differ between force file and position file: "
                f"{symbols[:3]}... vs {pos_symbols[:3]}..."
            )
        if pos_energies is not None:
            logger.info(
                f"  Energy range (Hartree): "
                f"{np.min(pos_energies):.6f} to {np.max(pos_energies):.6f}"
            )

    cell_times = cell_data = None
    if cfg.cell_file:
        cell_times, cell_data = read_cell(cfg.cell_file)

    aligned = align_frames(
        frc_times, f_total,
        force_times, deriv_times, forces_all, derivs_per_cv,
        tol=cfg.time_tol,
        pos_times=pos_times, pos_data=pos_data,
        pos_energies=pos_energies,
        cell_times=cell_times, cell_data=cell_data,
    )

    return symbols, aligned, False


def load_extxyz(
    cfg,
    forces_all: np.ndarray,
    derivs_per_cv: list[np.ndarray],
) -> tuple[list[str], dict, bool]:
    """
    Input mode 2: a single engine-agnostic combined extxyz
    (cfg.in_extxyz_file). Frame alignment against cv_force/cv_derivs is
    verified by recomputing each CV from these positions and matching
    PLUMED's own COLVAR log (CheckAlignment.resolve_frame_offset), not by
    trusting any time field -- see that module's docstring for why a time
    field can't be assumed trustworthy across arbitrary DFT/MD engines.
    Energies are assumed already in eV (ASE/extxyz convention).
    """
    symbols, positions, f_total, energies, lattices = read_extxyz(cfg.in_extxyz_file)

    colvar_file = cfg.colvar_file or default_colvar_path(cfg.cv_force_file)
    if not colvar_file:
        raise ValueError(
            "No COLVAR file found. --in-extxyz requires --colvar (or a "
            "file named COLVAR next to --cv-force) to verify frame "
            "alignment."
        )

    offset, confirmed = resolve_frame_offset(cfg.cvs, positions, colvar_file, cells=lattices)
    if not confirmed:
        cvs_tried = ", ".join(f"{cv.name}(atoms={cv.atom_indices})" for cv in cfg.cvs)
        raise ValueError(
            f"Could not confirm the frame offset for any CV against COLVAR "
            f"-- refusing to guess. CVs tried (1-based atoms): {cvs_tried}. "
            f"See the per-CV diagnosis logged just above for the specific "
            f"cause; most often it means one CV's atom indices don't match "
            f"its real ATOMS= definition in plumed.dat (e.g. copied from a "
            f"different CV by mistake)."
        )
    logger.info(
        f"Frame alignment (via COLVAR): offset = {offset:+d} "
        f"(extxyz_frame_index = cv_force_row_index + offset)"
    )

    nframes = min(len(positions) - offset, len(forces_all), len(derivs_per_cv[0]))
    if nframes <= 0:
        raise ValueError(f"Frame offset {offset} leaves no overlapping frames")

    aligned = {
        # No trustworthy real time axis in this mode -- ordinal placeholder.
        "times": np.arange(nframes, dtype=float),
        "forces": f_total[offset:offset + nframes],
        "cv_forces": forces_all[:nframes],
        "cv_derivs": [d[:nframes] for d in derivs_per_cv],
        "matched_idx": np.arange(offset, offset + nframes),
        "positions": positions[offset:offset + nframes],
        "energies": energies[offset:offset + nframes],
    }
    if lattices is not None:
        aligned["cells"] = lattices[offset:offset + nframes]

    logger.info(f"Frame alignment: {nframes} matched frames (extxyz mode)")

    return symbols, aligned, True


# ──────────────────────────────────────────────────────────────────────
# Diagnostics
# ──────────────────────────────────────────────────────────────────────

def diagnostics(
    f_bias: np.ndarray,
    f_total: np.ndarray,
) -> None:
    """Log bias-vs-total force summary stats (correction_summary())."""
    logger.info("=== Diagnostics ===")

    stats = correction_summary(f_total, f_bias)
    logger.info(
        f"  |F_bias|  : mean={stats['bias_norm_mean']:.6f}, "
        f"max={stats['bias_norm_max']:.6f}"
    )
    logger.info(
        f"  |F_total| : mean={stats['total_norm_mean']:.6f}, "
        f"max={stats['total_norm_max']:.6f}"
    )
    logger.info(f"  Bias/Total ratio : {stats['bias_to_total_ratio']:.4f}")

    logger.info("  Top 5 atoms by max |bias force| (1-based):")
    for atom_idx, max_val in stats["top_atoms"]:
        logger.info(f"    atom {atom_idx + 1:4d}: {max_val:.6f}")


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # ── Logging ──
    if args.quiet:
        level = logging.ERROR
    elif args.verbose >= 2:
        level = logging.DEBUG
    elif args.verbose >= 1:
        level = logging.INFO
    else:
        level = logging.INFO

    logging.basicConfig(format="%(message)s", level=level, stream=sys.stderr)

    # ── Load config ──
    if args.config:
        cfg = load_yaml(args.config)
    else:
        if not args.cv_force or not args.cv_derivs:
            parser.error(
                "--cv-force and --cv-derivs are required when not "
                "using --config"
            )
        cfg = config_from_args(args)

    # Validate extxyz requirements
    if cfg.out_extxyz and not cfg.pos_file and not cfg.in_extxyz_file:
        parser.error(
            "--pos (native mode) or --in-extxyz is required when using "
            "--out-extxyz (need coordinates and energy for extxyz output)"
        )

    logger.info(cfg.summary())
    logger.info("")

    # ── Read PLUMED forces (same for both input modes) ──
    force_times, forces_all, cv_names = read_cv_forces(
        cfg.cv_force_file, ncvs_expected=cfg.ncvs,
    )
    for k, cv in enumerate(cfg.cvs):
        if cv.name.startswith("cv") and k < len(cv_names):
            cv.name = cv_names[k]

    # ── Read PLUMED derivatives (same for both input modes) ──
    deriv_times, derivs_per_cv = read_cv_derivs(
        cfg.cv_derivs_file, cfg.cvs,
    )

    # ── Load trajectory + align to cv_force/cv_derivs (mode-dependent) ──
    if cfg.in_extxyz_file:
        symbols, aligned, energy_already_ev = load_extxyz(
            cfg, forces_all, derivs_per_cv,
        )
    else:
        symbols, aligned, energy_already_ev = load_native(
            cfg, force_times, deriv_times, forces_all, derivs_per_cv,
        )

    # ── Frame selection ──
    aligned = select_frames(
        aligned,
        start=cfg.frame_start,
        end=cfg.frame_end,
        stride=cfg.frame_stride,
    )

    times = aligned["times"]
    f_tot_al = aligned["forces"]
    fcv_al = aligned["cv_forces"]
    dsdr_al = aligned["cv_derivs"]
    nframes = len(times)
    natoms = f_tot_al.shape[1]

    logger.info(f"After frame selection: {nframes} frames, {natoms} atoms")

    # ── Compute bias and correct ──
    f_bias = total_bias(cfg.cvs, fcv_al, dsdr_al, natoms)
    f_unbiased = remove_bias(f_tot_al, f_bias)

    logger.info("")
    logger.info("=== Shapes ===")
    logger.info(f"  F_total    : {f_tot_al.shape}")
    logger.info(f"  F_bias     : {f_bias.shape}")
    logger.info(f"  F_unbiased : {f_unbiased.shape}")
    for k, cv in enumerate(cfg.cvs):
        logger.info(
            f"  d({cv.name})/dR : {dsdr_al[k].shape}  "
            f"(atoms: {cv.atom_indices})"
        )

    # ── Diagnostics ──
    if cfg.validate:
        logger.info("")
        diagnostics(f_bias, f_tot_al)

    # ── Write outputs ──
    logger.info("")

    # Force-only XYZ
    write_xyz(cfg.out_xyz, symbols, times, f_unbiased)
    logger.info(f"Wrote corrected forces -> {cfg.out_xyz}")

    # Flat array
    np.savetxt(
        cfg.out_flat,
        f_unbiased.reshape(nframes, -1),
        fmt="%.10f",
    )
    logger.info(f"Wrote flat array       -> {cfg.out_flat}")

    # Bias forces (optional)
    if cfg.out_bias_xyz:
        write_xyz(cfg.out_bias_xyz, symbols, times, f_bias)
        logger.info(f"Wrote bias forces      -> {cfg.out_bias_xyz}")

    # ── Extended XYZ for ML ──
    if cfg.out_extxyz:
        if energy_already_ev:
            # --in-extxyz mode: energies came from the extxyz's own
            # energy= field, already in eV (ASE/extxyz convention).
            energies_ev = aligned["energies"]
        else:
            energies_ev = aligned["energies"] * HARTREE_TO_EV
            logger.info(
                f"  Energy converted: Hartree -> eV "
                f"(1 Ha = {HARTREE_TO_EV:.6f} eV)"
            )
        logger.info(
            f"  Energy range (eV): "
            f"{np.min(energies_ev):.6f} to {np.max(energies_ev):.6f}"
        )

        # Resolve lattice
        lattice_for_extxyz = None
        if "cells" in aligned:
            lattice_for_extxyz = aligned["cells"]  # (nframes, 3, 3)
        elif cfg.lattice:
            lattice_for_extxyz = np.array(cfg.lattice).reshape(3, 3)

        write_extxyz(
            cfg.out_extxyz,
            symbols=symbols,
            positions=aligned["positions"],
            forces=f_unbiased,
            energies=energies_ev,
            lattice=lattice_for_extxyz,
            pbc=cfg.pbc,
        )
        logger.info(f"Wrote extxyz           -> {cfg.out_extxyz}")

    logger.info("")
    logger.info(
        f"Done. {nframes} frames corrected across "
        f"{cfg.ncvs} CV(s): "
        + ", ".join(cv.name for cv in cfg.cvs)
        + "."
    )


if __name__ == "__main__":
    main()

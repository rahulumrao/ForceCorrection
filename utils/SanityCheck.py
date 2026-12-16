#!/usr/bin/env python3
"""
SanityCheck.py — Validate bias force correction from ForceCorrector.

Background
----------
In a metadynamics (or any CV-based enhanced sampling) simulation, the MD engine
reports total forces that include a PLUMED bias contribution:

    F_total_i(t) = F_DFT_i(t) + F_bias_i(t)

ForceCorrector reconstructs F_bias using the chain rule:

              K
    F_bias_i = SUM  f_k(t) * (ds_k/dR_i)(t)
              k=1

where:
    f_k(t)       = scalar bias force on CV k at time t  (PLUMED DUMPFORCES)
    ds_k/dR_i(t) = derivative of CV k w.r.t. atom i's position  (PLUMED DUMPDERIVATIVES)
    K            = number of collective variables

The corrected (unbiased) forces used for ML training are:

    F_DFT_i = F_total_i - F_bias_i

This script validates that F_bias was computed correctly via two independent checks.


Check #1 — Zero Net Bias Force
-------------------------------
Any bias derived from a scalar potential V_bias(s_1,...,s_K) is a conservative force.
By Newton's third law and translational invariance, the net force on the system
must vanish:

    SUM_i  F_bias_i(t)  =  0   for every frame t

Mathematically: since V_bias depends on positions only through the CVs, and each
CV is translationally invariant (e.g. a dihedral angle is unchanged by rigid
translation), the gradient of V_bias w.r.t. a global translation is zero:

    SUM_i  dV_bias/dR_i  =  SUM_i SUM_k (dV_bias/ds_k)(ds_k/dR_i)
                          =  SUM_k f_k * SUM_i (ds_k/dR_i)  =  0

This check catches: wrong atom index mapping, missing atoms, double-counting,
sign errors in the derivative accumulation.

Threshold: max|SUM_i F_bias_i| < 1e-10 eV/Å  (well above machine epsilon ~1e-16).


Check #2 — Element-wise Forward Reconstruction
-----------------------------------------------
F_bias is recomputed independently from scratch using pure NumPy broadcasting
(not the loop in compute_bias_forces) and compared element-by-element:

    F_bias_ref[f, global_i, xyz] += f_cv[f, k] * ds_dR[k][f, local_i, xyz]
                                     for each CV k, each atom local_i in CV k

The two implementations (compute_bias_forces loop vs. NumPy scatter-add here)
are logically distinct paths to the same formula. Agreement to floating-point
precision (0.0 difference) confirms:
    - local-to-global atom index translation is correct
    - shared atoms (appearing in multiple CVs) are accumulated, not overwritten
    - frame alignment between cv_force, cv_derivs, and extxyz is consistent

Note: a naive "project F_bias back onto dCV/dR and recover f_k" check does NOT
work when CVs share atoms (e.g. phi and psi both involve atoms 7, 9, 15 in
alanine dipeptide). On shared atoms, F_bias carries contributions from multiple
CVs, so the projection picks up cross-terms proportional to the Gram matrix
off-diagonals. Check #2 avoids this by verifying the forward direction only.

Threshold: max|F_bias - F_bias_ref| < 1e-10 eV/Å  (exact to floating point).

What this script does NOT catch: both checks here consume derivs_per_cv
*after* read_cv_derivs() has already combined PLUMED's raw per-slot
DUMPDERIVATIVES output into per-atom derivatives (see
ForceCorrector.py and MATH.md for that combination
step). So this script confirms the scatter-into-global-atom-array step is
self-consistent -- it can't by itself prove the slot-combination formula
is right, since both checks would agree even if that formula were wrong.
That formula was instead validated against independent single-point DFT
recomputes across 6 systems -- see CV_VALIDATION_REPORT.md.


Usage
-----
Run from the directory containing config.yaml and the trajectory files:

    # Basic — uses frc (and pos, if given) path from config.yaml
    python SanityCheck.py config.yaml

    # Override the forces trajectory (useful if it lives elsewhere)
    python SanityCheck.py config.yaml /path/to/btd-frc-1.xyz

    # Verbose — prints DEBUG-level parse details
    python SanityCheck.py config.yaml -v

    # From a different working directory (e.g. Codes/ folder)
    python SanityCheck.py /path/to/config.yaml /path/to/btd-frc-1.xyz

    # In a shell pipeline — check exit code
    python SanityCheck.py config.yaml && echo "OK to proceed" || echo "STOP: correction invalid"

Exit codes
----------
    0 — all checks passed
    1 — one or more checks failed

Dependencies
------------
    ForceCorrector.py, CheckAlignment.py, ComputeBias.py
    (must be on sys.path or same directory)
    numpy

Note on Check #0 and frame alignment
-------------------------------------
Before this check existed, load_inputs() below read f_total (from the
forces trajectory) and forces_all/derivs_per_cv (from cv_force/cv_derivs)
from their raw file starts and just truncated both to the shorter length
-- pure positional pairing, no real alignment. Neither Check #1 nor
Check #2 can detect that kind of misalignment, since both only look at
already-paired arrays. Check #0 (see check0_frame_offset() below) closes
that gap: it independently determines the correct frame offset using
CheckAlignment.py (recomputing a CV's value from raw positions and
matching it against PLUMED's own COLVAR log), and load_inputs() applies
that offset before anything else runs. It needs --pos in the config and
a COLVAR file next to cv_force to run; if either is missing, alignment
falls back to the old positional-truncation behavior with a clear warning
rather than failing outright.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# SanityCheck.py lives in Codes/utils/, one level below Codes/ itself --
# put Codes/ on sys.path so ForceCorrector and the src package (both
# siblings of utils/, not children of it) can be imported the same way
# ForceCorrector.py itself imports them.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ForceCorrector import read_cv_derivs
from src.utils import load_yaml, read_cv_forces, read_xyz
from src.ComputeBias import compute_bias_forces
from CheckAlignment import default_colvar_path, resolve_frame_offset

logger = logging.getLogger("SanityCheck")


def check0_frame_offset(cfg, pos_file: str, colvar_file: str) -> tuple[int, bool]:
    """
    Independently verify the frame offset between the trajectory and
    cv_force/cv_derivs, via CheckAlignment.resolve_frame_offset() (recompute
    each CV's value from raw positions, compare against PLUMED's own COLVAR
    log). Positions and forces come from CP2K in lockstep at the same MD
    steps, so an offset found here from --pos applies equally to --frc's
    forces.

    Returns
    -------
    offset : int
        trajectory_frame_index = cv_force/cv_derivs row index + offset.
        0 if no CV could be checked.
    offset_confirmed : bool
    """
    _times, _symbols, positions, _energies = read_xyz(pos_file, extract_energy=False)
    logger.info("--- Check #0: Frame alignment (trajectory vs cv_force/cv_derivs) ---")
    return resolve_frame_offset(cfg.cvs, positions, colvar_file)


def load_inputs(cfg, frc_override=None, colvar_override=None):
    frc_file = frc_override or cfg.frc_file
    if not Path(frc_file).exists():
        raise FileNotFoundError(f"Forces file not found: {frc_file}")

    _times, _symbols, f_total, _energies = read_xyz(frc_file, extract_energy=False)

    _, forces_all, _ = read_cv_forces(cfg.cv_force_file, cfg.ncvs)
    _, derivs_per_cv = read_cv_derivs(cfg.cv_derivs_file, cfg.cvs)

    colvar_file = colvar_override or default_colvar_path(cfg.cv_force_file)
    frame_offset = 0
    if cfg.pos_file and colvar_file:
        frame_offset, offset_confirmed = check0_frame_offset(cfg, cfg.pos_file, colvar_file)
        if offset_confirmed and frame_offset != 0:
            logger.info(f"  Applying detected frame offset: {frame_offset:+d}")
        logger.info("")
    else:
        logger.info("--- Check #0: Frame alignment ---")
        logger.info(
            "  Skipped (need both 'pos:' in the config and a COLVAR file next to "
            "cv_force to run this check) -- falling back to positional truncation."
        )
        logger.info("")

    if frame_offset >= 0:
        f_total_from_offset = f_total[frame_offset:]
    else:
        raise ValueError(f"Frame offset {frame_offset} is negative -- forces file starts after cv_force/cv_derivs")

    nframes = min(len(f_total_from_offset), len(forces_all), len(derivs_per_cv[0]))
    if nframes <= 0:
        raise ValueError(f"Frame offset {frame_offset} leaves no overlapping frames")

    if len(f_total_from_offset) != len(forces_all) or len(f_total_from_offset) != len(derivs_per_cv[0]):
        logger.warning(
            f"Frame count mismatch: xyz={len(f_total_from_offset)}, "
            f"cv_force={len(forces_all)}, cv_derivs={len(derivs_per_cv[0])}. "
            f"Using {nframes}."
        )

    return (
        f_total_from_offset[:nframes],
        forces_all[:nframes],
        [d[:nframes] for d in derivs_per_cv],
        nframes,
    )


def print_force_scale(f_total: np.ndarray, f_bias: np.ndarray) -> None:
    """Print force magnitudes so check thresholds can be judged in context."""
    f_dft = f_total - f_bias

    mean_total = float(np.mean(np.abs(f_total)))
    mean_bias  = float(np.mean(np.abs(f_bias)))
    mean_dft   = float(np.mean(np.abs(f_dft)))
    max_bias   = float(np.max(np.abs(f_bias)))
    frac       = mean_bias / mean_total if mean_total > 0 else 0.0

    logger.info("--- Force scale (put check thresholds in context) ---")
    logger.info(f"  Average force on atoms from MD (total)       : {mean_total:.4e}  eV/Å")
    logger.info(f"  Average PLUMED bias correction               : {mean_bias:.4e}  eV/Å  ({100*frac:.1f}% of total)")
    logger.info(f"  Largest bias force on any atom, any frame    : {max_bias:.4e}  eV/Å")
    logger.info(f"  Average DFT force after removing bias        : {mean_dft:.4e}  eV/Å")
    logger.info(f"  (Threshold 1e-10 is {1e-10/mean_bias:.1e}× smaller than mean bias — any error below that is negligible)")


def check1_zero_net_force(f_bias: np.ndarray) -> bool:
    """Sum of F_bias over all atoms must be zero per frame (conservative bias)."""
    net = f_bias.sum(axis=1)          # (nframes, 3)
    net_norm = np.linalg.norm(net, axis=1)
    max_net  = float(np.max(np.abs(net)))
    mean_net = float(np.mean(np.abs(net)))
    mean_bias = float(np.mean(np.abs(f_bias)))

    logger.info("--- Check #1: Bias forces must cancel across all atoms ---")
    logger.info("  (A physical bias from a CV potential cannot push the whole system in one direction)")
    logger.info(f"  Largest leftover push on system (any frame)  : {max_net:.6e}  eV/Å")
    logger.info(f"  Average leftover push across all frames      : {mean_net:.6e}  eV/Å")
    logger.info(f"  As fraction of mean bias magnitude           : {max_net/mean_bias:.2e}  (want < 1e-9)")

    worst = int(np.argmax(net_norm))
    logger.info(
        f"  Frame with worst imbalance (frame {worst})   : "
        f"[x={net[worst,0]:+.3e}, y={net[worst,1]:+.3e}, z={net[worst,2]:+.3e}]  eV/Å"
    )

    passed = max_net < 1e-10
    logger.info(f"  {'PASS' if passed else 'FAIL'}  (error must be < 1e-10 eV/Å)")
    return passed


def check2_element_wise_forward(
    f_bias: np.ndarray,
    forces_all: np.ndarray,
    derivs_per_cv: list,
    atom_indices_0based: list,
    natoms: int,
) -> bool:
    """F_bias must match manual chain-rule scatter exactly, atom by atom."""
    f_bias_ref = np.zeros_like(f_bias)
    for k in range(forces_all.shape[1]):
        for local_idx, global_idx in enumerate(atom_indices_0based[k]):
            f_bias_ref[:, global_idx, :] += (
                forces_all[:, k, None] * derivs_per_cv[k][:, local_idx, :]
            )

    err = np.abs(f_bias - f_bias_ref)
    max_err  = float(np.max(err))
    mean_err = float(np.mean(err))
    mean_bias = float(np.mean(np.abs(f_bias)))

    worst_flat = int(np.argmax(err))
    wf, wa, wc = np.unravel_index(worst_flat, err.shape)
    cname = "xyz"[wc]

    logger.info("--- Check #2: Two ways of computing bias force must agree atom-by-atom ---")
    logger.info("  (ForceCorrector loop vs. fresh NumPy scatter — different code, same formula)")
    logger.info(f"  Largest disagreement on any atom, any frame  : {max_err:.6e}  eV/Å")
    logger.info(f"  Average disagreement across all atoms/frames : {mean_err:.6e}  eV/Å")
    logger.info(f"  As fraction of mean bias magnitude           : {max_err/mean_bias:.2e}  (want < 1e-9)")
    logger.info(f"  Worst case location  → frame {wf}, atom {wa} ({cname}-component)")
    logger.info(f"  Computed value there : {f_bias[wf, wa, wc]:+.6e}  eV/Å")
    logger.info(f"  Reference value there: {f_bias_ref[wf, wa, wc]:+.6e}  eV/Å")
    logger.info(f"  Exact floating-point match: {np.allclose(f_bias, f_bias_ref, atol=1e-14)}")

    passed = max_err < 1e-10
    logger.info(f"  {'PASS' if passed else 'FAIL'}  (error must be < 1e-10 eV/Å)")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Sanity-check bias force correction.")
    parser.add_argument("config", metavar="config.yaml")
    parser.add_argument("frc", nargs="?", default=None,
                        help="Override the forces trajectory (frc) path from config (optional)")
    parser.add_argument("--colvar", default=None,
                        help="Override the COLVAR path used by Check #0 (default: COLVAR next to cv_force)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
        stream=sys.stderr,
    )

    cfg = load_yaml(args.config)
    logger.info(f"Config : {args.config}")
    logger.info(f"Forces : {args.frc or cfg.frc_file}")
    logger.info("")

    f_total, forces_all, derivs_per_cv, nframes = load_inputs(cfg, args.frc, args.colvar)
    natoms = f_total.shape[1]
    atom_indices_0based = [[a - 1 for a in cv.atom_indices] for cv in cfg.cvs]

    f_bias = compute_bias_forces(
        f_cv=forces_all,
        ds_dR_list=derivs_per_cv,
        atom_indices_list=atom_indices_0based,
        natoms_total=natoms,
    )

    logger.info(f"Frames : {nframes}   Atoms : {natoms}   CVs : {cfg.ncvs}")
    logger.info("")

    print_force_scale(f_total, f_bias)
    logger.info("")

    p1 = check1_zero_net_force(f_bias)
    logger.info("")
    p2 = check2_element_wise_forward(
        f_bias, forces_all, derivs_per_cv, atom_indices_0based, natoms
    )

    logger.info("")
    all_passed = p1 and p2
    logger.info(f"=== {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'} ===")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()

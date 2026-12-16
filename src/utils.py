#!/usr/bin/env python3
"""
utils.py — I/O, config, and CLI plumbing for ForceCorrector.py.

No bias-correction physics here: XYZ/extxyz/cell readers and writers,
unit conversions, YAML/CLI config loading, argument parsing. The math
lives in ForceCorrector.py and ComputeBias.py.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("ForceCorrector")


# ──────────────────────────────────────────────────────────────────────
# Unit conversions
# ──────────────────────────────────────────────────────────────────────

HARTREE_TO_EV = 27.211386245988


# ──────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────

@dataclass
class CVSpec:
    """One collective variable: name + 1-based atom indices."""
    name: str
    atom_indices: list[int]  # 1-based

    @property
    def num_atoms(self) -> int:
        return len(self.atom_indices)

    def __str__(self) -> str:
        atoms_str = ",".join(str(a) for a in self.atom_indices)
        return f"{self.name}(atoms=[{atoms_str}])"


@dataclass
class Config:
    """
    Full run configuration.

    Input is either the native CP2K pair (frc_file, optionally pos_file)
    or a single engine-agnostic combined extxyz (in_extxyz_file) -- exactly
    one of frc_file / in_extxyz_file must be set. See read_extxyz() and
    ForceCorrector.py's --in-extxyz handling for how the latter aligns
    frames (via CheckAlignment.resolve_frame_offset against colvar_file,
    not a time field).
    """
    cv_force_file: str
    cv_derivs_file: str
    cvs: list[CVSpec]
    frc_file: Optional[str] = None
    pos_file: Optional[str] = None
    in_extxyz_file: Optional[str] = None
    colvar_file: Optional[str] = None
    cell_file: Optional[str] = None
    lattice: Optional[list[float]] = None  # 9 floats (3x3 row-major)
    pbc: list[bool] = field(default_factory=lambda: [True, True, True])
    out_extxyz: Optional[str] = None
    out_xyz: str = "forces_unbiased.xyz"
    out_flat: str = "forces_unbiased.dat"
    out_bias_xyz: Optional[str] = None
    frame_start: int = 0
    frame_end: Optional[int] = None
    frame_stride: int = 1
    time_tol: float = 1e-8
    validate: bool = True

    @property
    def ncvs(self) -> int:
        return len(self.cvs)

    def summary(self) -> str:
        lines = ["=== Configuration ==="]
        if self.in_extxyz_file:
            lines.append(f"  Input extxyz   : {self.in_extxyz_file}")
            lines.append(f"  COLVAR file    : {self.colvar_file or '(auto-detect next to cv_force)'}")
        else:
            lines.append(f"  Force file     : {self.frc_file}")
            if self.pos_file:
                lines.append(f"  Position file  : {self.pos_file}")
        lines += [
            f"  CV force file  : {self.cv_force_file}",
            f"  CV derivs file : {self.cv_derivs_file}",
            f"  CVs ({self.ncvs}):",
        ]
        for i, cv in enumerate(self.cvs):
            lines.append(f"    [{i + 1}] {cv}")
        if self.cell_file:
            lines.append(f"  Cell file      : {self.cell_file}")
        elif self.lattice:
            L = self.lattice
            lines.append(
                f"  Lattice        : "
                f"[{L[0]:.4f} {L[1]:.4f} {L[2]:.4f}] "
                f"[{L[3]:.4f} {L[4]:.4f} {L[5]:.4f}] "
                f"[{L[6]:.4f} {L[7]:.4f} {L[8]:.4f}]"
            )
        pbc_str = " ".join("T" if p else "F" for p in self.pbc)
        lines.append(f"  PBC            : {pbc_str}")
        lines += [
            f"  Frame range    : start={self.frame_start}, "
            f"end={self.frame_end}, stride={self.frame_stride}",
        ]
        if self.out_extxyz:
            lines.append(f"  Output extxyz  : {self.out_extxyz}")
        lines += [
            f"  Output XYZ     : {self.out_xyz}",
            f"  Output flat    : {self.out_flat}",
        ]
        if self.out_bias_xyz:
            lines.append(f"  Bias XYZ       : {self.out_bias_xyz}")
        lines.append(f"  Time tol       : {self.time_tol}")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────
# I/O — XYZ trajectory reader (forces or positions + energy)
# ──────────────────────────────────────────────────────────────────────

def read_xyz(
    filename: str,
    extract_energy: bool = False,
) -> tuple[np.ndarray, list[str], np.ndarray, Optional[np.ndarray]]:
    """
    Read an XYZ trajectory (positions or forces). Comment line must
    contain ``time = <value>``; ``E = <value>`` too if extract_energy.

    Returns times (nframes,), symbols, data (nframes,natoms,3),
    energies (nframes,) or None.
    """
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"XYZ file not found: {filename}")

    times: list[float] = []
    frames: list[list[list[float]]] = []
    energies: list[float] = []
    symbols_ref: Optional[list[str]] = None

    with open(filename) as f:
        lineno = 0
        while True:
            line = f.readline()
            lineno += 1
            if not line:
                break
            line = line.strip()
            if not line:
                continue

            try:
                natoms = int(line)
            except ValueError:
                raise ValueError(
                    f"{filename}:{lineno}: expected atom count, got '{line}'"
                )

            comment = f.readline().rstrip("\n")
            lineno += 1

            m_time = re.search(r"time\s*=\s*([-+0-9.eE]+)", comment)
            if not m_time:
                raise ValueError(
                    f"{filename}:{lineno}: could not parse 'time = ...' "
                    f"from comment: {comment}"
                )
            time = float(m_time.group(1))

            if extract_energy:
                m_energy = re.search(r"E\s*=\s*([-+0-9.eE]+)", comment)
                if not m_energy:
                    raise ValueError(
                        f"{filename}:{lineno}: could not parse 'E = ...' "
                        f"from comment: {comment}"
                    )
                energies.append(float(m_energy.group(1)))

            symbols: list[str] = []
            coords: list[list[float]] = []
            for _ in range(natoms):
                parts = f.readline().split()
                lineno += 1
                if len(parts) < 4:
                    raise ValueError(
                        f"{filename}:{lineno}: malformed atom line "
                        f"(need >=4 columns): {parts}"
                    )
                symbols.append(parts[0])
                coords.append(
                    [float(parts[1]), float(parts[2]), float(parts[3])]
                )

            if symbols_ref is None:
                symbols_ref = symbols
            elif symbols != symbols_ref:
                raise ValueError(
                    f"{filename}: atom symbols changed at time={time} "
                    f"(expected {symbols_ref[:3]}..., got {symbols[:3]}...)"
                )

            times.append(time)
            frames.append(coords)

    nframes = len(times)
    if nframes == 0:
        raise ValueError(f"{filename}: no frames found")

    logger.info(
        f"Read {nframes} frames ({len(symbols_ref)} atoms: "
        f"{symbols_ref[0]}...{symbols_ref[-1]}) from {filename}"
    )

    energy_arr = np.array(energies) if energies else None
    return np.array(times), symbols_ref, np.array(frames), energy_arr


def write_xyz(
    filename: str,
    symbols: list[str],
    times: np.ndarray,
    data: np.ndarray,
    energy_placeholder: float = 0.0,
) -> None:
    """Write forces/positions in XYZ trajectory format."""
    with open(filename, "w") as f:
        for i, (t, frame) in enumerate(zip(times, data)):
            f.write(f"{len(symbols):6d}\n")
            f.write(
                f" i = {i:8d}, time = {t:12.3f}, "
                f"E = {energy_placeholder:18.10f}\n"
            )
            for sym, vec in zip(symbols, frame):
                f.write(
                    f"{sym:>3s} {vec[0]:20.10f} "
                    f"{vec[1]:20.10f} {vec[2]:20.10f}\n"
                )


# ──────────────────────────────────────────────────────────────────────
# I/O — CP2K cell file
# ──────────────────────────────────────────────────────────────────────

def read_cell(filename: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse a CP2K cell file (``step time ax ay az bx by bz cx cy cz [vol]``).

    Returns times (nsteps,), cells (nsteps,3,3) row-major.
    """
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Cell file not found: {filename}")

    times: list[float] = []
    cells: list[list[float]] = []

    with open(filename) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split()
            # Expect: step time ax ay az bx by bz cx cy cz [volume]
            if len(cols) < 11:
                continue
            try:
                t = float(cols[1])
                cell_vals = [float(cols[i]) for i in range(2, 11)]
            except (ValueError, IndexError):
                continue
            times.append(t)
            cells.append(cell_vals)

    if not times:
        raise ValueError(f"No cell data found in {filename}")

    cells_arr = np.array(cells).reshape(-1, 3, 3)
    logger.info(f"Read {len(times)} cell frames from {filename}")

    return np.array(times), cells_arr


# ──────────────────────────────────────────────────────────────────────
# I/O — Extended XYZ writer
# ──────────────────────────────────────────────────────────────────────

def write_extxyz(
    filename: str,
    symbols: list[str],
    positions: np.ndarray,
    forces: np.ndarray,
    energies: np.ndarray,
    lattice: Optional[np.ndarray] = None,
    pbc: list[bool] = None,
) -> None:
    """
    Write an extended XYZ file for ML training: positions (A), forces
    (eV/A), energies (eV), optional lattice (3,3) or (nframes,3,3).
    """
    if pbc is None:
        pbc = [True, True, True]

    nframes = len(energies)
    natoms = len(symbols)
    pbc_str = " ".join("T" if p else "F" for p in pbc)

    # Handle static vs dynamic lattice
    if lattice is not None:
        if lattice.ndim == 2:
            # Static lattice, broadcast to all frames
            lattice = np.broadcast_to(
                lattice[None, :, :], (nframes, 3, 3)
            ).copy()

    with open(filename, "w") as f:
        for i in range(nframes):
            f.write(f"{natoms}\n")

            # Build comment line
            parts = []

            if lattice is not None:
                L = lattice[i].flatten()
                lat_str = " ".join(f"{v:.4f}" for v in L)
                parts.append(f'Lattice="{lat_str}"')

            parts.append(
                'Properties=species:S:1:pos:R:3:forces:R:3'
            )
            parts.append(f"energy={energies[i]:.10f}")
            parts.append(f'pbc="{pbc_str}"')

            f.write(" ".join(parts) + "\n")

            # Atom lines: symbol  px py pz  fx fy fz
            for j in range(natoms):
                sym = symbols[j]
                px, py, pz = positions[i, j]
                fx, fy, fz = forces[i, j]
                f.write(
                    f"{sym:>3s} {px:12.7f} {py:12.7f} {pz:12.7f}"
                    f" {fx:12.7f} {fy:12.7f} {fz:12.7f}\n"
                )


# ──────────────────────────────────────────────────────────────────────
# I/O — Extended XYZ reader (engine-agnostic combined trajectory)
# ──────────────────────────────────────────────────────────────────────

def read_extxyz(
    filename: str,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Read a combined extxyz trajectory (positions, forces, energy, and
    optionally a per-frame lattice) via ASE -- unlike read_xyz() above,
    this makes no assumption about a "time=" comment field, so it works
    with combined trajectories from any DFT/MD engine, not just CP2K's
    native format. Deliberately does NOT use any time metadata for frame
    alignment; ForceCorrector.py's --in-extxyz mode instead aligns
    these frames against cv_force/cv_derivs via
    CheckAlignment.resolve_frame_offset() (recompute each CV from these
    positions, match against PLUMED's own COLVAR log) -- see that
    module's docstring for why a time field can't be trusted in general.

    Assumes ASE/extxyz's standard units: Angstrom, eV, eV/Angstrom.

    Returns
    -------
    symbols : list of str
    positions : ndarray, shape (nframes, natoms, 3)
    forces : ndarray, shape (nframes, natoms, 3)
    energies : ndarray, shape (nframes,)
    lattices : ndarray, shape (nframes, 3, 3), or None if no frame has one
    """
    from ase.io import read as ase_read

    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"extxyz file not found: {filename}")

    frames = ase_read(str(path), index=":", format="extxyz")
    if not frames:
        raise ValueError(f"{filename}: no frames found")

    # ASE auto-attaches a SinglePointCalculator when it sees "forces" in
    # Properties= and "energy=" in the comment line, so both are read via
    # get_forces()/get_potential_energy() (calculator results), not
    # atoms.arrays/atoms.info directly.
    symbols_ref = frames[0].get_chemical_symbols()
    positions = []
    forces = []
    energies = []
    for i, atoms in enumerate(frames):
        symbols = atoms.get_chemical_symbols()
        if symbols != symbols_ref:
            raise ValueError(
                f"{filename}: atom symbols changed at frame {i} "
                f"(expected {symbols_ref[:3]}..., got {symbols[:3]}...)"
            )
        try:
            frame_forces = atoms.get_forces()
        except Exception as error:
            raise ValueError(f"{filename}: frame {i} has no forces: {error}") from error
        try:
            frame_energy = atoms.get_potential_energy()
        except Exception as error:
            raise ValueError(f"{filename}: frame {i} has no energy: {error}") from error

        positions.append(atoms.get_positions())
        forces.append(frame_forces)
        energies.append(frame_energy)

    positions = np.array(positions)
    forces = np.array(forces)
    energies = np.array(energies)

    if all(atoms.cell.volume > 0 for atoms in frames):
        lattices = np.array([np.array(atoms.cell) for atoms in frames])
    else:
        lattices = None

    logger.info(
        f"Read {len(frames)} frames ({len(symbols_ref)} atoms: "
        f"{symbols_ref[0]}...{symbols_ref[-1]}) from {filename}"
    )

    return symbols_ref, positions, forces, energies, lattices


# ──────────────────────────────────────────────────────────────────────
# I/O — PLUMED header parsing
# ──────────────────────────────────────────────────────────────────────

def read_fields(filename: str) -> Optional[list[str]]:
    """Field names from PLUMED's ``#! FIELDS`` header line, or None."""
    with open(filename) as f:
        for line in f:
            s = line.strip()
            if s.startswith("#! FIELDS"):
                return s.split()[2:]
            if not s.startswith("#") and not s.startswith("@") and s:
                break
    return None


# ──────────────────────────────────────────────────────────────────────
# I/O — PLUMED DUMPFORCES (multi-column)
# ──────────────────────────────────────────────────────────────────────

def read_cv_forces(
    filename: str,
    ncvs_expected: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Parse PLUMED DUMPFORCES. Returns times (nsteps,), forces (nsteps,ncvs),
    cv_names.
    """
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"PLUMED force file not found: {filename}")

    fields = read_fields(filename)
    cv_names = fields[1:] if fields is not None else None

    times: list[float] = []
    rows: list[list[float]] = []

    with open(filename) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("@"):
                continue
            cols = s.split()
            times.append(float(cols[0]))
            rows.append([float(c) for c in cols[1:]])

    if not times:
        raise ValueError(f"No data rows found in {filename}")

    forces = np.array(rows)
    ncvs = forces.shape[1]

    if cv_names is None:
        cv_names = [f"cv{i + 1}" for i in range(ncvs)]

    if len(cv_names) != ncvs:
        raise ValueError(
            f"{filename}: FIELDS header lists {len(cv_names)} CVs "
            f"but data has {ncvs} value columns"
        )

    if ncvs_expected is not None and ncvs != ncvs_expected:
        raise ValueError(
            f"{filename}: expected {ncvs_expected} CV columns, found {ncvs}. "
            f"Number of --cv-atoms groups must match columns in {filename}."
        )

    logger.info(
        f"Read {len(times)} steps x {ncvs} CVs "
        f"({', '.join(cv_names)}) from {filename}"
    )
    return np.array(times), forces, cv_names


# ──────────────────────────────────────────────────────────────────────
# Time alignment
# ──────────────────────────────────────────────────────────────────────

def align_frames(
    xyz_times: np.ndarray,
    xyz_data: np.ndarray,
    plumed_force_times: np.ndarray,
    plumed_deriv_times: np.ndarray,
    forces_all: np.ndarray,
    derivs_all: list[np.ndarray],
    tol: float = 1e-8,
    # Optional extras to co-align
    pos_times: Optional[np.ndarray] = None,
    pos_data: Optional[np.ndarray] = None,
    pos_energies: Optional[np.ndarray] = None,
    cell_times: Optional[np.ndarray] = None,
    cell_data: Optional[np.ndarray] = None,
) -> dict:
    """
    Match all data sources by timestamp, keeping only frames present
    everywhere. Returns dict with times, forces, cv_forces, cv_derivs,
    matched_idx, and positions/energies/cells if given.
    """
    # Check force/deriv time consistency
    n_check = min(len(plumed_force_times), len(plumed_deriv_times))
    if not np.allclose(
        plumed_force_times[:n_check],
        plumed_deriv_times[:n_check],
        atol=tol, rtol=0,
    ):
        diffs = np.abs(
            plumed_force_times[:n_check] - plumed_deriv_times[:n_check]
        )
        idx = int(np.argmax(diffs > tol))
        raise ValueError(
            f"cv_force and cv_derivs times diverge near index {idx}: "
            f"force_t={plumed_force_times[idx]}, "
            f"deriv_t={plumed_deriv_times[idx]}"
        )

    if len(plumed_force_times) != len(plumed_deriv_times):
        raise ValueError(
            f"cv_force has {len(plumed_force_times)} steps but "
            f"cv_derivs has {len(plumed_deriv_times)} steps"
        )

    # Build lookup maps
    plumed_map = {
        round(t, 8): i for i, t in enumerate(plumed_force_times)
    }
    pos_map = (
        {round(t, 8): i for i, t in enumerate(pos_times)}
        if pos_times is not None
        else None
    )
    cell_map = (
        {round(t, 8): i for i, t in enumerate(cell_times)}
        if cell_times is not None
        else None
    )

    # Collect matches
    out: dict[str, list] = {
        "times": [], "forces": [], "cv_forces": [],
        "matched_idx": [],
    }
    out_derivs = [[] for _ in derivs_all]

    if pos_map is not None:
        out["positions"] = []
        out["energies"] = []
    if cell_map is not None:
        out["cells"] = []

    for i, t in enumerate(xyz_times):
        key = round(t, 8)

        # Must match PLUMED
        if key not in plumed_map:
            continue
        j_pl = plumed_map[key]

        # If pos file given, must also match there
        if pos_map is not None and key not in pos_map:
            continue
        # cell is optional per-frame
        if cell_map is not None and key not in cell_map:
            continue

        out["times"].append(t)
        out["forces"].append(xyz_data[i])
        out["cv_forces"].append(forces_all[j_pl])
        out["matched_idx"].append(i)
        for k, dv in enumerate(derivs_all):
            out_derivs[k].append(dv[j_pl])

        if pos_map is not None:
            j_pos = pos_map[key]
            out["positions"].append(pos_data[j_pos])
            if pos_energies is not None:
                out["energies"].append(pos_energies[j_pos])

        if cell_map is not None:
            out["cells"].append(cell_data[cell_map[key]])

    if not out["times"]:
        xyz_t0 = xyz_times[0]
        xyz_t1 = xyz_times[1] if len(xyz_times) > 1 else xyz_t0
        pl_t0 = plumed_force_times[0]
        pl_t1 = (
            plumed_force_times[1]
            if len(plumed_force_times) > 1
            else pl_t0
        )
        raise ValueError(
            f"No matching times found between data sources.\n"
            f"  XYZ force times start: {xyz_t0}, {xyz_t1}, ...\n"
            f"  PLUMED times start:    {pl_t0}, {pl_t1}, ...\n"
            f"Common cause: CP2K writes frame 0 at t=0.0 but PLUMED "
            f"starts at the first MD step (e.g. t=0.5)."
        )

    # Convert to arrays
    result = {
        "times": np.array(out["times"]),
        "forces": np.array(out["forces"]),
        "cv_forces": np.array(out["cv_forces"]),
        "cv_derivs": [np.array(d) for d in out_derivs],
        "matched_idx": np.array(out["matched_idx"], dtype=int),
    }
    if "positions" in out:
        result["positions"] = np.array(out["positions"])
    if "energies" in out and out["energies"]:
        result["energies"] = np.array(out["energies"])
    if "cells" in out:
        result["cells"] = np.array(out["cells"])

    n_skip_xyz = len(xyz_times) - len(result["times"])
    n_skip_pl = len(plumed_force_times) - len(result["times"])
    logger.info(
        f"Time alignment: {len(result['times'])} matched frames "
        f"(skipped {n_skip_xyz} XYZ, {n_skip_pl} PLUMED)"
    )

    return result


# ──────────────────────────────────────────────────────────────────────
# Frame selection
# ──────────────────────────────────────────────────────────────────────

def select_frames(
    aligned: dict,
    start: int = 0,
    end: Optional[int] = None,
    stride: int = 1,
) -> dict:
    """Apply start/end/stride to every array in the alignment dict."""
    n = len(aligned["times"])
    end_idx = min(end, n) if end is not None else n
    sel = slice(start, end_idx, stride)

    result = {}
    for key, val in aligned.items():
        if key == "cv_derivs":
            result[key] = [arr[sel] for arr in val]
        elif isinstance(val, np.ndarray):
            result[key] = val[sel]
        else:
            result[key] = val

    return result


# ──────────────────────────────────────────────────────────────────────
# Config from YAML
# ──────────────────────────────────────────────────────────────────────

def cvs_from_list(cv_entries: list[dict]) -> list[CVSpec]:
    """
    CVSpecs from YAML's list form (``cvs: [{name, atoms}, ...]``), in
    list order (must match PLUMED's ARG= order).
    """
    cvs = []
    for cv_entry in cv_entries:
        atoms = cv_entry["atoms"]
        if isinstance(atoms, str):
            atoms = [int(x) for x in atoms.split(",")]
        name = cv_entry.get("name", f"cv{len(cvs) + 1}")
        cvs.append(CVSpec(name=name, atom_indices=atoms))
    return cvs


def cvs_from_dict(cv_atoms_by_name: dict, cv_force_file: str) -> list[CVSpec]:
    """
    CVSpecs from YAML's named-dict form (``cv_atoms: {name: atoms}``).
    A dict has no reliable order in YAML, so CV order is taken from
    cv_force's own ``#! FIELDS`` header (PLUMED's real ARG= order) and
    matched against these names by name.
    """
    fields = read_fields(cv_force_file)

    if fields is None:
        logger.warning(
            f"{cv_force_file}: no '#! FIELDS' header found -- using "
            f"cv_atoms insertion order instead. This is only safe if that "
            f"insertion order already matches PLUMED's ARG= order."
        )
        cv_names_in_file_order = list(cv_atoms_by_name.keys())
    else:
        cv_names_in_file_order = fields[1:]   # drop the leading "time" column

    missing_atoms = [name for name in cv_names_in_file_order if name not in cv_atoms_by_name]
    if missing_atoms:
        raise ValueError(
            f"CVs listed in {cv_force_file}'s FIELDS header have no atoms "
            f"given under cv_atoms: {missing_atoms}\n"
            f"  FIELDS header CVs : {cv_names_in_file_order}\n"
            f"  cv_atoms keys     : {list(cv_atoms_by_name.keys())}"
        )

    unused_entries = [name for name in cv_atoms_by_name if name not in cv_names_in_file_order]
    if unused_entries:
        logger.warning(f"cv_atoms entries not found in {cv_force_file}'s FIELDS header (ignored): {unused_entries}")

    cvs = []
    for name in cv_names_in_file_order:
        atoms = cv_atoms_by_name[name]
        if isinstance(atoms, str):
            atoms = [int(x) for x in atoms.split(",")]
        cvs.append(CVSpec(name=name, atom_indices=list(atoms)))
    return cvs


def load_yaml(path: str) -> Config:
    """Load Config from a YAML file (CVs as ``cvs:`` list or ``cv_atoms:`` dict)."""
    try:
        import yaml
    except ImportError:
        raise ImportError(
            "PyYAML is required for --config. "
            "Install with: pip install pyyaml"
        )

    with open(path) as f:
        d = yaml.safe_load(f)

    recognized_keys = {
        "frc", "in_extxyz", "colvar", "cv_force", "cv_derivs", "cvs",
        "cv_atoms", "pos", "cell_file", "lattice", "pbc", "output",
        "frames", "time_tolerance", "validate",
    }
    unrecognized_keys = set(d) - recognized_keys
    if unrecognized_keys:
        logger.warning(
            f"{path}: unrecognized top-level key(s), ignored: "
            f"{sorted(unrecognized_keys)}. Recognized keys: "
            f"{sorted(recognized_keys)}."
        )

    if "cvs" in d:
        cvs = cvs_from_list(d["cvs"])
    elif "cv_atoms" in d:
        cvs = cvs_from_dict(d["cv_atoms"], d["cv_force"])
    else:
        raise ValueError(
            "YAML config must define CVs, either as 'cvs:' (a list) or "
            "'cv_atoms:' (a name -> atoms mapping)."
        )

    if ("frc" in d) == ("in_extxyz" in d):
        raise ValueError(
            "YAML config must set exactly one of 'frc' (native CP2K forces "
            "trajectory) or 'in_extxyz' (engine-agnostic combined extxyz)."
        )

    out = d.get("output", {})
    frames = d.get("frames", {})
    lattice_raw = d.get("lattice", None)
    lattice = [float(x) for x in lattice_raw] if lattice_raw else None
    pbc_raw = d.get("pbc", [True, True, True])
    pbc = [bool(x) for x in pbc_raw]

    return Config(
        frc_file=d.get("frc"),
        in_extxyz_file=d.get("in_extxyz"),
        colvar_file=d.get("colvar"),
        cv_force_file=d["cv_force"],
        cv_derivs_file=d["cv_derivs"],
        cvs=cvs,
        pos_file=d.get("pos", None),
        cell_file=d.get("cell_file", None),
        lattice=lattice,
        pbc=pbc,
        out_extxyz=out.get("extxyz", None),
        out_xyz=out.get("xyz", "forces_unbiased.xyz"),
        out_flat=out.get("flat", "forces_unbiased.dat"),
        out_bias_xyz=out.get("bias_xyz", None),
        frame_start=frames.get("start", 0),
        frame_end=frames.get("end", None),
        frame_stride=frames.get("stride", 1),
        time_tol=d.get("time_tolerance", 1e-8),
        validate=d.get("validate", True),
    )


# ──────────────────────────────────────────────────────────────────────
# Config from CLI
# ──────────────────────────────────────────────────────────────────────

def config_from_args(args: argparse.Namespace) -> Config:
    """Build Config from parsed CLI arguments."""
    if not args.cv_atoms:
        raise ValueError(
            "No CV atoms specified. Use --cv-atoms to define which atoms "
            "each CV acts on, e.g. --cv-atoms 1,4 1,2"
        )

    cv_names = None
    fields = read_fields(args.cv_force)
    if fields is not None:
        cv_names = fields[1:]

    cvs = []
    for i, atoms_str in enumerate(args.cv_atoms):
        atoms = [int(x) for x in atoms_str.split(",")]
        name = (
            cv_names[i]
            if cv_names and i < len(cv_names)
            else f"cv{i + 1}"
        )
        cvs.append(CVSpec(name=name, atom_indices=atoms))

    if cv_names and len(cvs) != len(cv_names):
        logger.warning(
            f"--cv-atoms provides {len(cvs)} CVs but force file header "
            f"lists {len(cv_names)}: {cv_names}. "
            f"Make sure the ordering matches."
        )

    lattice = None
    if args.lattice:
        if len(args.lattice) == 9:
            lattice = args.lattice
        elif len(args.lattice) == 3:
            # Shorthand: a b c for orthorhombic cell
            a, b, c = args.lattice
            lattice = [a, 0, 0, 0, b, 0, 0, 0, c]
        else:
            raise ValueError(
                f"--lattice expects 3 (orthorhombic) or 9 values, "
                f"got {len(args.lattice)}"
            )

    pbc = [True, True, True]
    if args.no_pbc:
        pbc = [False, False, False]

    return Config(
        frc_file=args.frc,
        in_extxyz_file=args.in_extxyz,
        colvar_file=args.colvar,
        cv_force_file=args.cv_force,
        cv_derivs_file=args.cv_derivs,
        cvs=cvs,
        pos_file=args.pos,
        cell_file=args.cell_file,
        lattice=lattice,
        pbc=pbc,
        out_extxyz=args.out_extxyz,
        out_xyz=args.out_xyz,
        out_flat=args.out_flat,
        out_bias_xyz=args.out_bias_xyz,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        frame_stride=args.frame_stride,
        time_tol=args.time_tol,
        validate=not args.no_validate,
    )


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Remove PLUMED bias forces from CP2K trajectory forces\n"
            "and produce ML-ready extended XYZ training data.\n\n"
            "PLUMED writes all CV data as columns in shared files\n"
            "(DUMPFORCES, DUMPDERIVATIVES). Each --cv-atoms entry\n"
            "maps to one column, in the same order as PLUMED's ARG=."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  # Produce extxyz for ML training (2 CVs):\n"
            "  %(prog)s --frc btd-frc-1.xyz --pos btd-pos-1.xyz \\\n"
            "      --cv-force cv_force --cv-derivs cv_derivs \\\n"
            "      --cv-atoms 1,4 1,2 \\\n"
            "      --lattice 17.0 0 0  0 17.0 0  0 0 17.0 \\\n"
            "      --out-extxyz train.xyz\n\n"
            "  # With a time-dependent cell file:\n"
            "  %(prog)s --frc btd-frc-1.xyz --pos btd-pos-1.xyz \\\n"
            "      --cv-force cv_force --cv-derivs cv_derivs \\\n"
            "      --cv-atoms 1,4 1,2 \\\n"
            "      --cell-file btd-1.cell \\\n"
            "      --out-extxyz train.xyz\n\n"
            "  # Orthorhombic cell shorthand:\n"
            "  %(prog)s ... --lattice 17.0 17.0 17.0\n\n"
            "  # From config file:\n"
            "  %(prog)s --config run.yaml\n\n"
            "  # Engine-agnostic combined extxyz instead of native CP2K files\n"
            "  # (frame alignment verified against COLVAR, not a time field):\n"
            "  %(prog)s --in-extxyz traj.xyz --colvar COLVAR \\\n"
            "      --cv-force cv_force --cv-derivs cv_derivs \\\n"
            "      --cv-atoms 1,4 1,2 --out-extxyz train.xyz\n\n"
            "unit conversions:\n"
            "  Energy : Hartree -> eV  (1 Ha = 27.2114 eV)\n"
            "  Forces : assumed eV/A (PLUMED UNITS LENGTH=A ENERGY=eV)\n"
            "  --in-extxyz : assumed already in ASE/extxyz's standard units\n"
            "  (Angstrom, eV, eV/Angstrom) -- no Hartree conversion applied\n"
        ),
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--config", metavar="YAML",
        help="YAML configuration file (alternative to CLI flags)",
    )
    mode.add_argument(
        "--frc", metavar="FILE",
        help="Biased force XYZ trajectory from CP2K (native CP2K input mode)",
    )
    mode.add_argument(
        "--in-extxyz", metavar="FILE",
        help=(
            "Combined biased trajectory (positions+forces+energy, "
            "optionally lattice) as one extxyz file, from any DFT/MD "
            "engine -- alternative to --frc/--pos for non-CP2K workflows. "
            "Requires --colvar (or a COLVAR file next to --cv-force) since "
            "frame alignment is verified by recomputing each CV from these "
            "positions and matching PLUMED's own COLVAR log, not by "
            "trusting any time field in the extxyz."
        ),
    )

    cp2k = parser.add_argument_group("CP2K inputs")
    cp2k.add_argument(
        "--pos", metavar="FILE",
        help=(
            "CP2K position XYZ trajectory (has energy in Hartree). "
            "Required for --out-extxyz."
        ),
    )

    plumed = parser.add_argument_group("PLUMED inputs")
    plumed.add_argument(
        "--cv-force", metavar="FILE",
        help="PLUMED DUMPFORCES file (columns: time cv1 cv2 ...)",
    )
    plumed.add_argument(
        "--cv-derivs", metavar="FILE",
        help="PLUMED DUMPDERIVATIVES file",
    )
    plumed.add_argument(
        "--cv-atoms", nargs="+", metavar="ATOMS",
        help=(
            "Comma-separated 1-based atom indices for each CV, "
            "one entry per CV in ARG= order. "
            "Example: --cv-atoms 1,4 1,2"
        ),
    )
    plumed.add_argument(
        "--colvar", metavar="FILE",
        help=(
            "PLUMED COLVAR file (PRINT ARG=* FILE=COLVAR). Required with "
            "--in-extxyz; defaults to a file named COLVAR next to "
            "--cv-force if not given."
        ),
    )

    cell = parser.add_argument_group("cell / lattice")
    cell_ex = cell.add_mutually_exclusive_group()
    cell_ex.add_argument(
        "--lattice", type=float, nargs="+", metavar="V",
        help=(
            "Lattice vectors: 9 values (ax ay az bx by bz cx cy cz) "
            "or 3 values (a b c) for orthorhombic. In Angstrom."
        ),
    )
    cell_ex.add_argument(
        "--cell-file", metavar="FILE",
        help="CP2K cell file (time-dependent lattice)",
    )
    cell.add_argument(
        "--no-pbc", action="store_true",
        help="Set pbc to F F F (default: T T T)",
    )

    out = parser.add_argument_group("output options")
    out.add_argument(
        "--out-extxyz", metavar="FILE",
        help=(
            "Output extended XYZ with positions, corrected forces, and "
            "energy (eV) — ready for ML training"
        ),
    )
    out.add_argument(
        "--out-xyz", default="forces_unbiased.xyz",
        help="Output XYZ with corrected forces (default: forces_unbiased.xyz)",
    )
    out.add_argument(
        "--out-flat", default="forces_unbiased.dat",
        help="Output flat array, nframes x 3N (default: forces_unbiased.dat)",
    )
    out.add_argument(
        "--out-bias-xyz", default=None,
        help="Write bias forces to XYZ for inspection",
    )

    sel = parser.add_argument_group("frame selection")
    sel.add_argument(
        "--frame-start", type=int, default=0,
        help="First matched frame to include (default: 0)",
    )
    sel.add_argument(
        "--frame-end", type=int, default=None,
        help="Last frame, exclusive (default: all)",
    )
    sel.add_argument(
        "--frame-stride", type=int, default=1,
        help="Frame stride (default: 1)",
    )

    misc = parser.add_argument_group("miscellaneous")
    misc.add_argument(
        "--time-tol", type=float, default=1e-8,
        help="Tolerance for time matching (default: 1e-8)",
    )
    misc.add_argument(
        "--no-validate", action="store_true",
        help="Skip diagnostic checks",
    )
    misc.add_argument(
        "-v", "--verbose", action="count", default=0,
        help="Increase verbosity (-v info, -vv debug)",
    )
    misc.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress all output except errors",
    )

    return parser

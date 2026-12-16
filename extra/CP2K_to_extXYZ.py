#!/usr/bin/env python3
"""
cp2k_to_extxyz.py

Convert CP2K position, force, and cell trajectory files into a single
extended XYZ trajectory.

Assumptions
-----------
- positions are in Angstrom
- forces are already in eV/Angstrom
- energy in the comment line is in Hartree and will be converted to eV

Input files
-----------
1. POS file, e.g. btd-pos-1.xyz
   Format:
       <natoms>
       i = 0, time = 0.000, E = -26.2422737419
       C   x   y   z
       ...

2. FRC file, e.g. btd-frc-1.xyz
   Same frame structure as POS, but x y z columns are forces

3. CELL file, e.g. btd-1.cell
   Columns:
       step time Ax Ay Az Bx By Bz Cx Cy Cz volume

Output
------
Extended XYZ with:
- Lattice
- positions
- forces
- frame index
- time
- energy (in eV)
- pbc = T T T
"""

import argparse
import re
import sys
from pathlib import Path

HARTREE_TO_EV = 27.211386245988


def parse_comment_line(comment):
    """
    Parse a CP2K trajectory comment line like:
    i =        0, time =        0.000, E =       -26.2422737419
    """
    m_idx = re.search(r"i\s*=\s*(\d+)", comment)
    m_time = re.search(r"time\s*=\s*([-+0-9.eE]+)", comment)
    m_energy = re.search(r"E\s*=\s*([-+0-9.eE]+)", comment)

    info = {}
    if m_idx:
        info["frame_index"] = int(m_idx.group(1))
    if m_time:
        info["time_fs"] = float(m_time.group(1))
    if m_energy:
        info["energy_hartree"] = float(m_energy.group(1))
        info["energy"] = info["energy_hartree"] * HARTREE_TO_EV
    return info


def parse_cp2k_xyz_trajectory(path):
    """
    Parse a CP2K-style XYZ trajectory file.

    Returns a list of frames:
    [
        {
            "natoms": int,
            "comment": str,
            "frame_index": int | None,
            "time_fs": float | None,
            "energy_hartree": float | None,
            "energy": float | None,
            "symbols": [...],
            "values": [[x, y, z], ...]
        },
        ...
    ]
    """
    frames = []
    path = Path(path)

    with path.open("r") as f:
        while True:
            line = f.readline()
            if not line:
                break

            line = line.strip()
            if not line:
                continue

            try:
                natoms = int(line)
            except ValueError as exc:
                raise ValueError(f"{path}: expected atom count line, got: {line!r}") from exc

            comment = f.readline()
            if not comment:
                raise ValueError(f"{path}: missing comment line after atom count")
            comment = comment.rstrip("\n")

            info = parse_comment_line(comment)
            symbols = []
            values = []

            for atom_i in range(natoms):
                atom_line = f.readline()
                if not atom_line:
                    raise ValueError(
                        f"{path}: unexpected EOF while reading atoms "
                        f"for frame {len(frames)}"
                    )

                cols = atom_line.split()
                if len(cols) < 4:
                    raise ValueError(
                        f"{path}: malformed atom line in frame {len(frames)}: {atom_line!r}"
                    )

                symbol = cols[0]
                try:
                    x, y, z = map(float, cols[1:4])
                except ValueError as exc:
                    raise ValueError(
                        f"{path}: non-numeric coordinates/forces in frame {len(frames)}: {atom_line!r}"
                    ) from exc

                symbols.append(symbol)
                values.append([x, y, z])

            frame = {
                "natoms": natoms,
                "comment": comment,
                "symbols": symbols,
                "values": values,
            }
            frame.update(info)
            frames.append(frame)

    if not frames:
        raise ValueError(f"{path}: no frames found")

    return frames


def parse_cell_file(path):
    """
    Parse CP2K .cell file.

    Expected columns after the header:
      step time Ax Ay Az Bx By Bz Cx Cy Cz volume

    Returns a list of dicts:
    [
        {
            "frame_index": step,
            "time_fs": time,
            "lattice": [Ax, Ay, Az, Bx, By, Bz, Cx, Cy, Cz]
        },
        ...
    ]
    """
    cells = []
    path = Path(path)

    with path.open("r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue

            cols = s.split()
            if len(cols) < 11:
                raise ValueError(f"{path}: malformed cell line: {line!r}")

            try:
                step = int(cols[0])
                time_fs = float(cols[1])
                ax, ay, az = map(float, cols[2:5])
                bx, by, bz = map(float, cols[5:8])
                cx, cy, cz = map(float, cols[8:11])
            except ValueError as exc:
                raise ValueError(f"{path}: invalid numeric data in line: {line!r}") from exc

            cells.append(
                {
                    "frame_index": step,
                    "time_fs": time_fs,
                    "lattice": [ax, ay, az, bx, by, bz, cx, cy, cz],
                }
            )

    if not cells:
        raise ValueError(f"{path}: no cell entries found")

    return cells


def validate_trajectories(pos_frames, frc_frames, cell_frames):
    if len(pos_frames) != len(frc_frames):
        raise ValueError(
            f"Number of position frames ({len(pos_frames)}) does not match "
            f"number of force frames ({len(frc_frames)})"
        )

    if len(pos_frames) != len(cell_frames):
        raise ValueError(
            f"Number of position frames ({len(pos_frames)}) does not match "
            f"number of cell frames ({len(cell_frames)})"
        )

    for i, (p, f, c) in enumerate(zip(pos_frames, frc_frames, cell_frames)):
        if p["natoms"] != f["natoms"]:
            raise ValueError(
                f"Frame {i}: natoms mismatch between pos ({p['natoms']}) "
                f"and frc ({f['natoms']})"
            )

        if p["symbols"] != f["symbols"]:
            raise ValueError(
                f"Frame {i}: element ordering mismatch between pos and frc"
            )

        p_idx = p.get("frame_index")
        f_idx = f.get("frame_index")
        c_idx = c.get("frame_index")

        if p_idx is not None and f_idx is not None and p_idx != f_idx:
            raise ValueError(
                f"Frame {i}: frame index mismatch between pos ({p_idx}) and frc ({f_idx})"
            )

        if p_idx is not None and c_idx is not None and p_idx != c_idx:
            raise ValueError(
                f"Frame {i}: frame index mismatch between pos ({p_idx}) and cell ({c_idx})"
            )


def extxyz_escape(value):
    """
    Quote values for extxyz comment line when needed.
    """
    text = str(value)
    if any(ch.isspace() for ch in text) or '"' in text:
        text = text.replace('"', '\\"')
        return f'"{text}"'
    return text


def build_comment_line(frame_pos, frame_cell):
    """
    Build extended XYZ comment line.
    """
    lattice_str = " ".join(f"{x:.4f}" for x in frame_cell["lattice"])

    fields = {
        "Lattice": f'"{lattice_str}"',
        "Properties": "species:S:1:pos:R:3:forces:R:3",
        "energy": f"{frame_pos['energy']:.8f}",
        "energy_hartree": f"{frame_pos['energy_hartree']:.10f}",
        "frame_index": frame_pos.get("frame_index", -1),
        "time_fs": frame_pos.get("time_fs", frame_cell.get("time_fs", 0.0)),
        "pbc": '"T T T"',
    }

    return " ".join(f"{key}={value}" for key, value in fields.items())


def write_extxyz(pos_frames, frc_frames, cell_frames, output_path):
    output_path = Path(output_path)

    with output_path.open("w") as out:
        for p, f, c in zip(pos_frames, frc_frames, cell_frames):
            natoms = p["natoms"]
            out.write(f"{natoms}\n")
            out.write(build_comment_line(p, c) + "\n")

            for symbol, pos, force in zip(p["symbols"], p["values"], f["values"]):
                out.write(
                    f"{symbol:2s} "
                    f"{pos[0]:16.8f} {pos[1]:16.8f} {pos[2]:16.8f} "
                    f"{force[0]:16.8f} {force[1]:16.8f} {force[2]:16.8f}\n"
                )


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Convert CP2K position, force, and cell trajectory files into an extended XYZ file. "
            "Coordinates are assumed to be in Angstrom, forces in eV/Angstrom, "
            "and energies in Hartree which are converted to eV."
        )
    )
    parser.add_argument(
        "--pos",
        required=True,
        help="CP2K positions trajectory file, e.g. btd-pos-1.xyz",
    )
    parser.add_argument(
        "--frc",
        required=True,
        help="CP2K forces trajectory file, e.g. btd-frc-1.xyz",
    )
    parser.add_argument(
        "--cell",
        required=True,
        help="CP2K cell trajectory file, e.g. btd-1.cell",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="reference.extxyz",
        help="Output extended XYZ file",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        pos_frames = parse_cp2k_xyz_trajectory(args.pos)
        frc_frames = parse_cp2k_xyz_trajectory(args.frc)
        cell_frames = parse_cell_file(args.cell)

        validate_trajectories(pos_frames, frc_frames, cell_frames)
        write_extxyz(pos_frames, frc_frames, cell_frames, args.output)

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Wrote {len(pos_frames)} frames to {args.output}")
    print("Units:")
    print("  positions: Angstrom")
    print("  forces   : eV/Angstrom")
    print("  energy   : eV")


if __name__ == "__main__":
    main()

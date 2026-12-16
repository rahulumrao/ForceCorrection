# `ForceCorrection` Remove Biased Forces from the AIMD Trajectory

This contains the tools to remove forces added through enhanced sampling bias in an *ab initio* molecular dynamics trajectory. 

The main entry point is **`ForceCorrector.py`**.

---

## Table of contents

1. [Objective](#1-objective)
2. [Installation / requirements](#2-installation--requirements)
3. [Input files](#3-input-files)
   - 3.1 [YAML configuration reference](#31-yaml-configuration-reference)
   - 3.2 [CLI reference](#32-cli-reference)
   - 3.3 [Output files](#33-output-files)
4. [Usage](#4-usage)
5. [Repository layout](#5-repository-layout)
6. [Unit conventions](#6-unit-conventions)
7. [Scope and limitations](#7-scope-and-limitations)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Objective

**Problem.** In enhanced sampling molecular dynamics (e.g., metadynamics, umbrella sampling, steered MD), a bias potential $`V_\mathrm{bias}(\mathbf{s}(\mathbf{R}))`$, defined over a set of collective variables (CVs) $`\mathbf{s} = \{s_k\}`$, is added to the physical potential energy surface (PES) to accelerate the sampling of rare events. The nuclear forces propagated by the integrator, and written to the force output by the MD engine (CP2K with PLUMED), are therefore the **total** forces, i.e., the sum of the physical (DFT) and bias contributions acting on each atom:

```math
\mathbf{F}_{\mathrm{total}}(t) = \mathbf{F}_{\mathrm{physical}}(t) + \mathbf{F}_{\mathrm{bias}}(t)
```

where

```math
\mathbf{F}_\mathrm{bias} = -\frac{\partial V_\mathrm{bias}}{\partial \mathbf{R}}
```

Training a machine-learned interatomic potential (MLIP) requires the physical force $`\mathbf{F}_\mathrm{physical}`$, i.e., the force from an unbiased DFT calculation for the same atomic configuration. In CP2K, the forces written are the total forces $`\mathbf{F}_\mathrm{total}`$. $`\mathbf{F}_\mathrm{bias}`$ therefore must be reconstructed from the PLUMED output and subtracted from the total force to get $`\mathbf{F}_{\mathrm{physical}}`$.

**Solution.** Because the bias depends on the atomic positions only
through the CVs, the bias force on atom $`i`$ follows from the chain rule,
summed over all CVs $`k`$:

```math
\mathbf{F}_\mathrm{bias}^{i}(t) = -\frac{\partial V_\mathrm{bias}}{\partial \mathbf{R}_i}
= \sum_k f_k(t)\, \frac{\partial s_k}{\partial \mathbf{R}_i},
\qquad
f_k(t) = -\frac{\partial V_\mathrm{bias}}{\partial s_k}
```

Here $`f_k(t)`$ is the scalar bias force acting on CV $`k`$, and $`\partial s_k / \partial \mathbf{R}_i`$ is the gradient of CV $`k`$ with respect to the position of atom $`i`$. PLUMED writes both quantities at every MD step: $`f_k(t)`$ through the `DUMPFORCES` action and $`\partial s_k / \partial \mathbf{R}_i`$ through the `DUMPDERIVATIVES` action. Once $`\mathbf{F}_\mathrm{bias}`$ has been reconstructed, the physical force follows by subtraction, $`\mathbf{F}_\mathrm{physical}(t) = \mathbf{F}_\mathrm{total}(t) - \mathbf{F}_\mathrm{bias}(t)`$. This step does not depend on the CV type and is implemented in `src/ComputeBias.py`.

The only CV-type-specific step is mapping the derivatives written by PLUMED onto atoms. For chain-geometric CVs (`ANGLE`, `TORSION`), PLUMED internally duplicates every internal atom of the chain before computing derivatives, so a CV defined on $`N`$ atoms produces $`2(N-1)`$ derivative
vectors in `cv_derivs` rather than $`N`$. (`DISTANCE`, with $`N = 2`$, has no internal atom and needs no correction.) The per-atom gradient is recovered by summing the two vectors that belong to each internal atom; this is done by `n_slots()` and `slots_to_atoms()` in `ForceCorrector.py`. The full derivation is given in **[`MATH.md`](MATH.md)**.

The tool currently supports chain-geometric CVs only; see
[§7](#7-scope-and-limitations) for the cases that are out of scope.

**Example.** Diels-Alder reaction biased with `MOVINGRESTRAINT` on two `DISTANCE` CVs. Reference ("true") forces are from single-point DFT calculations on the same configurations. Left: $`\mathbf{F}_\mathrm{total}`$ vs. $`\mathbf{F}_\mathrm{true}`$; middle: $`\mathbf{F}_\mathrm{physical}`$ vs.
$`\mathbf{F}_\mathrm{true}`$; right: error distribution of recovered $`\mathbf{F}_\mathrm{physical}`$.

<p align="center"><img src="figures/parity.jpeg" width="100%"></p>

---

## 2. Installation / requirements

Requires Python ≥ 3.9 and the following packages:

```bash
pip install numpy ase
pip install pyyaml   # optional: only needed for YAML input (--config)
```

---

## 3. Input files

| File | Source | Contents |
|---|---|---|
| Forces (`--frc`) | CP2K `<PROJECT>-frc-1.xyz` | Total forces per atom, per frame |
| Positions (`--pos`, optional) | CP2K `<PROJECT>-pos-1.xyz` | Positions and energy (Hartree); required for `--out-extxyz` |
| Cell (`--cell-file`, optional) | CP2K `<PROJECT>-1.cell` | Time-dependent cell; alternative to `--lattice` |
| `cv_force` (`--cv-force`) | PLUMED `DUMPFORCES` | Scalar bias force $`f_k`$ per CV, per step |
| `cv_derivs` (`--cv-derivs`) | PLUMED `DUMPDERIVATIVES` | Raw CV derivatives per step |
| `COLVAR` (`--colvar`, optional) | PLUMED `PRINT` | CV values; used only with `--in-extxyz`. Found automatically if named `COLVAR` and placed next to `cv_force` |

> [!IMPORTANT]
> A single `DUMPFORCES` and a single `DUMPDERIVATIVES` action (`ARG=cv1,cv2,...`) should cover all biased CVs. The CV order given to the tool (`--cv-atoms` or YAML `cvs:`) must match this `ARG=` order.

Each trajectory frame must be paired with the PLUMED rows (`cv_force`, `cv_derivs`) of the same MD step; a one-step mismatch silently subtracts
the wrong bias. How this pairing is done depends on the input mode:

**Non-CP2K input (`--in-extxyz`).** A single extended-XYZ file with positions, forces and energy (units: $`\mathring{\mathrm{A}}`$, eV, eV/$`\mathring{\mathrm{A}}`$) replaces `--frc`/`--pos`. Since such a file may lack a reliable time field, no time matching is done; instead, each CV is recomputed from the positions and matched to the CV values in PLUMED's `COLVAR` file (`cv_force` holds only forces, not CV values). A file named `COLVAR` next to `cv_force` is used automatically.

Inputs are given either as a YAML file (`--config`) or as CLI flags.

### 3.1 YAML configuration reference

```yaml
frc: btd-frc-1.xyz            # OR: in_extxyz: traj.xyz
pos: btd-pos-1.xyz
cv_force: cv_force
cv_derivs: cv_derivs

cvs:                          # order = PLUMED ARG= order
  - name: d1
    atoms: [1, 4]
  - name: d2
    atoms: [1, 2]
# OR: cv_atoms: {d1: [1, 4], d2: [1, 2]}   (order read from cv_force header)

lattice: [17.0, 0, 0, 0, 17.0, 0, 0, 0, 17.0]
# OR: cell_file: btd-1.cell

output:
  extxyz: train.xyz
  xyz: forces_unbiased.xyz
  flat: forces_unbiased.dat
  bias_xyz: bias_forces.xyz

pbc: [true, true, true]

frames:
  start: 0
  end: null
  stride: 1
```

**Required keys:**
- `frc` or `in_extxyz` (exactly one)
- `cv_force` and `cv_derivs`
- `cvs` (ordered list) or `cv_atoms` (name $`\rightarrow`$ atoms; order is read from the `#! FIELDS` header of `cv_force`)

All other keys are optional and default to the CLI values ([§3.2](#32-cli-reference)).

### 3.2 CLI reference

Run `python ForceCorrector.py -h` for the full list.

**Mode (one required)**
| Flag | Description |
|---|---|
| `--config YAML` | Read all inputs from a YAML file |
| `--frc FILE` | CP2K force trajectory |
| `--in-extxyz FILE` | Combined extended-XYZ trajectory (any engine) |

**CP2K inputs**
| Flag | Description |
|---|---|
| `--pos FILE` | Atomic configuration trajectory |

**PLUMED inputs**
| Flag | Description |
|---|---|
| `--cv-force FILE` | PLUMED `DUMPFORCES` file |
| `--cv-derivs FILE` | PLUMED `DUMPDERIVATIVES` file |
| `--cv-atoms ATOMS [ATOMS ...]` | One comma-separated, 1-based atom list per CV, in `ARG=` order (e.g. `--cv-atoms 1,4 1,2`) |
| `--colvar FILE` | PLUMED `COLVAR` file, for `--in-extxyz` (default: `COLVAR` next to `--cv-force`) |

**Cell / lattice**
| Flag | Description |
|---|---|
| `--lattice V [V ...]` | 9 values (full 3×3, row-major) or 3 (orthorhombic a,b,c), in $`\mathring{\mathrm{A}}`$ |
| `--cell-file FILE` | CP2K cell file |
| `--no-pbc` | Set `pbc` to `F F F` (default `T T T`) |

**Output options**
| Flag | Default | Description |
|---|---|---|
| `--out-extxyz FILE` | *(none)* | ML-ready extended XYZ: positions, corrected forces, energy (eV), lattice |
| `--out-xyz FILE` | `forces_unbiased.xyz` | Corrected forces, XYZ format |
| `--out-flat FILE` | `forces_unbiased.dat` | Corrected forces, flat `nframes × 3N` array |
| `--out-bias-xyz FILE` | *(none)* | Reconstructed bias forces, for debugging |

**Frame selection**
| Flag | Default | Description |
|---|---|---|
| `--frame-start N` | `0` | First matched frame to include |
| `--frame-end N` | all | Last frame, exclusive |
| `--frame-stride N` | `1` | Keep every Nth frame |

**Miscellaneous**
| Flag | Default | Description |
|---|---|---|
| `--time-tol T` | `1e-8` | Tolerance for matching timestamps across files |
| `--no-validate` | off | Skip the diagnostic summary |
| `-v`, `-vv` | INFO | Increase log verbosity (`-vv` = DEBUG) |
| `-q`, `--quiet` | off | Suppress all output except errors |

### 3.3 Output files

| Output | Format | Written |
|---|---|---|
| `--out-xyz` | XYZ trajectory of $`\mathbf{F}_\mathrm{physical}`$ | always |
| `--out-flat` | Plain-text `nframes × 3N` array of $`\mathbf{F}_\mathrm{physical}`$ | always |
| `--out-bias-xyz` | XYZ trajectory of the reconstructed $`\mathbf{F}_\mathrm{bias}`$ | if requested |
| `--out-extxyz` | Extended XYZ for MLIP training: species, positions ($`\mathring{\mathrm{A}}`$), forces (eV/$`\mathring{\mathrm{A}}`$), energy (eV), `Lattice`, `pbc` | if requested (needs `--pos` in `--frc` mode) |

In `--out-extxyz`, a static `--lattice` is written to every frame; with `--cell-file`, each frame gets its own cell.

---

## 4. Usage

### Minimal (force output only)

```bash
python ForceCorrector.py \
    --frc btd-frc-1.xyz \
    --cv-force cv_force --cv-derivs cv_derivs \
    --cv-atoms 1,4 1,2
```

This corrects two `DISTANCE`-style CVs (`d1`: atoms 1 and 4; `d2`: atoms 1 and 2) and writes `forces_unbiased.xyz` + `forces_unbiased.dat` (defaults). For a CV spanning more atoms (`ANGLE`, `TORSION`), list all of them in order, e.g. `1,2,3,4` for a 4-atom `TORSION`.

### Full extended-XYZ output for ML training

```bash
python ForceCorrector.py \
    --frc btd-frc-1.xyz \
    --pos btd-pos-1.xyz \
    --cv-force cv_force --cv-derivs cv_derivs \
    --cv-atoms 1,4 1,2 \
    --lattice 17.0 0 0  0 17.0 0  0 0 17.0 \
    --out-extxyz train.xyz
```

`--pos` is required here: extended XYZ needs the positions and energy of every frame.

### With a time-dependent cell

```bash
python ForceCorrector.py \
    --frc btd-frc-1.xyz \
    --pos btd-pos-1.xyz \
    --cv-force cv_force --cv-derivs cv_derivs \
    --cv-atoms 1,4 1,2 \
    --cell-file btd-1.cell \
    --out-extxyz train.xyz
```

`--lattice` and `--cell-file` are mutually exclusive: use `--lattice` for a fixed (NVT-style) box, `--cell-file` when the cell varies frame to frame (NPT).

### Orthorhombic lattice shorthand

```bash
python ForceCorrector.py ... --lattice 17.0 17.0 17.0
```

Three values are expanded to a diagonal 3×3 box; nine values are taken as
the full row-major matrix `ax ay az bx by bz cx cy cz`.

### Via a YAML config file

```bash
python ForceCorrector.py --config config.yaml
```

`--config` and the CLI-flag mode (`--frc ...`) are mutually exclusive, pick one. See [§3.1](#31-yaml-configuration-reference) for the full schema.

---

## 5. Repository layout

```
Codes
├── ForceCorrector.py           # main script: builds and subtracts F_bias
├── src
│   ├── ComputeBias.py          # CV-agnostic chain-rule bias sum and subtraction
│   └── utils.py                # I/O, unit conversion, YAML/CLI configuration
├── utils
│   ├── CheckAlignment.py       # check frame alignment
│   └── SanityCheck.py          # validates the force correction
├── extra
│   └── CP2K_to_extXYZ.py       # converts CP2K output pos/frc/cell files into extxyz for input
└── figures                     # README figures
```

---

## 6. Unit conventions

| Quantity | Source unit | Written unit |
|---|---|---|
| Forces (CP2K) | eV/$`\mathring{\mathrm{A}}`$ (requires `UNIT eV*angstrom^-1` in `&MOTION/&PRINT/&FORCES`) | eV/$`\mathring{\mathrm{A}}`$ (unchanged) |
| PLUMED `cv_force` | eV per CV unit (PLUMED `UNITS LENGTH=A ENERGY=eV`): eV/$`\mathring{\mathrm{A}}`$ for `DISTANCE`, eV/rad for `ANGLE`/`TORSION` | unchanged |
| PLUMED `cv_derivs` | CV unit per $`\mathring{\mathrm{A}}`$: dimensionless for `DISTANCE`, rad/$`\mathring{\mathrm{A}}`$ for `ANGLE`/`TORSION` | unchanged |
| $`\mathbf{F}_\mathrm{bias} = \sum_k f_k\,\partial s_k/\partial \mathbf{R}_i`$ | eV/$`\mathring{\mathrm{A}}`$ for all CV types | eV/$`\mathring{\mathrm{A}}`$ |
| Energy (CP2K) | Hartree | eV (`1 Ha = 27.211386245988 eV`) |
| Lattice | $`\mathring{\mathrm{A}}`$ | $`\mathring{\mathrm{A}}`$ (unchanged) |

---

## 7. Scope and limitations

> **Note:** Only geometric CVs built from a sequence of atoms connected by pairwise vectors, e.g., `DISTANCE`, `ANGLE` (3-atom form only), `TORSION`, are supported. The parameter-duplication handling in
> `n_slots()`/`slots_to_atoms()` is specific to how PLUMED evaluates *these* CVs;
> see also [`MATH.md` §3](MATH.md#3-how-plumed-represents-chain-geometric-cvs-internally).

<!-- > **Note** `COORDINATION`, `RMSD`, and other CV types compute and report
> derivatives differently and are **not** handled. -->

---

## 8. Troubleshooting

**`expected N CV columns but got M`**
The number of CVs given (`--cv-atoms`, or `cvs`/`cv_atoms` in YAML) does not match the number of CV columns in `cv_derivs`. Check against `ARG=` in `plumed.dat`.

**`missing parameter N for CV '...'`**
The atom count given for this CV does not match its `ATOMS=` list in `plumed.dat`, so `cv_derivs` lacks the expected derivative rows.

**`cv_force and cv_derivs times diverge near index N`**
The two files come from different runs, or one is truncated. Use both files from the same PLUMED run.

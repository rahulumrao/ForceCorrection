# Removing Bias Forces from an Enhanced-Sampling *ab initio* Molecular Dynamics Trajectory

Here we derive the physics behind the bias force correction implementation, using collective variables (CVs) computed by [PLUMED](https://www.plumed.org). The implementation is split across three modules: `src/utils.py` (I/O, configuration, CLI parsing), `src/ComputeBias.py` (the CV-agnostic chain-rule sum and subtraction), and `ForceCorrector.py` (the PLUMED-specific derivative bookkeeping and `main()`). See [`README.md`](README.md) for the full module layout, CLI, and YAML reference.

**Scope.** This document derives the general math for recovering true per-atom force for any geometric CV (`DISTANCE`, 3-atom `ANGLE`, `TORSION`).

---

## 1. Problem statement

During enhanced-sampling MD, the MD engine integrates the **total** force:

```math
\mathbf{F}_\mathrm{total}(t) = \mathbf{F}_\mathrm{physical}(t) + \mathbf{F}_\mathrm{bias}(t)
```

$`\mathbf{F}_\mathrm{physical}`$ is the force required for downstream use (ML training, free-energy analysis, etc.). $`\mathbf{F}_\mathrm{bias}`$ is whatever the enhanced-sampling method (e.g., metadynamics, umbrella sampling, steered MD) adds on top, acting through one or more collective variables (CVs).

The objective is to recover
$`\mathbf{F}_\mathrm{physical}(t) = \mathbf{F}_\mathrm{total}(t) - \mathbf{F}_\mathrm{bias}(t)`$
for every frame, without re-running a separate single-point DFT calculation on every frame.

---

## 2. Chain rule for the bias force

The bias potential depends on atomic positions **only** through the CV(s):

```math
V_\mathrm{bias} = V_\mathrm{bias}(s_1, s_2, \ldots, s_K)
```

By the chain rule, the bias force on atom $`i`$ is:

```math
\mathbf{F}_\mathrm{bias}^{i}(t) = -\frac{\partial V_\mathrm{bias}}{\partial \mathbf{R}_i}
= \sum_k f_k(t) \, \frac{\partial s_k}{\partial \mathbf{R}_i}
```

where:

- $`f_k(t) = -\dfrac{\partial V_\mathrm{bias}}{\partial s_k}`$: scalar force   on CV $`k`$, written by in PLUMED's `DUMPFORCES` action (`generic` module,   `src/generic/DumpForces.cpp`; file `cv_force` here).
- $`\dfrac{\partial s_k}{\partial \mathbf{R}_i}`$: derivative of CV $`k`$ with respect to the position of atom $`i`$, written by PLUMED's `DUMPDERIVATIVES` action (`generic` module,  `src/generic/DumpDerivatives.cpp`; file `cv_derivs` here).

This sum is computed by `compute_bias_forces()` in `src/ComputeBias.py`.

---

## 3. How PLUMED represents chain-geometric CVs internally

Correctly reconstructing $`\partial s_k/\partial \mathbf{R}_i`$ per atom requires understanding how PLUMED internally evaluates geometric CVs (`DISTANCE`, `ANGLE`, `TORSION`). See module source
(`plumed-2.9.3/src/colvar/{Distance,Angle,Torsion}.cpp`).

A geometric CV defined on atoms $`A_1, A_2, \ldots, A_N`$ is **not** evaluated as a function of $`N`$ independent atoms internally. It is evaluated as a function of $`N-1`$ **connecting vectors**:

```math
\begin{aligned}
\mathbf{v}_1 &= A_2 - A_1 \\
\mathbf{v}_2 &= A_3 - A_2 \\
&\ \ \vdots \\
\mathbf{v}_{N-1} &= A_N - A_{N-1}
\end{aligned}
```

The CV value $`s`$ itself is a function of these connecting vectors:

- **`DISTANCE`** ($`N=2`$, one connecting vector, the bond vector): $`s`$ is its length,

  ```math
  s = |\mathbf{v}_1|
  ```

- [**`ANGLE`**](https://www.plumed.org/doc-v2.9/user-doc/html/_a_n_g_l_e.html) ($`N=3`$, two connecting vectors meeting at the central atom $`A_2`$): $`s`$ is the angle between the two bonds radiating from $`A_2`$, i.e., $`A_1 - A_2`$ and $`A_3 - A_2`$. This is the supplement of the angle between $`\mathbf{v}_1`$ and $`\mathbf{v}_2`$:

  ```math
  s = \arccos\left(\frac{-\,\mathbf{v}_1 \cdot \mathbf{v}_2}{|\mathbf{v}_1|\,|\mathbf{v}_2|}\right)
  ```

- [**`TORSION`**](https://www.plumed.org/doc-v2.9/user-doc/html/_t_o_r_s_i_o_n.html) ($`N=4`$, three connecting vectors): $`\mathbf{v}_1, \mathbf{v}_2`$ span one plane and $`\mathbf{v}_2, \mathbf{v}_3`$ a second plane; $`s`$ is the dihedral angle between them. With

  ```math
  \mathbf{n}_1 = \mathbf{v}_1 \times \mathbf{v}_2, \qquad
  \mathbf{n}_2 = \mathbf{v}_2 \times \mathbf{v}_3, \qquad
  \mathbf{m}_1 = \mathbf{n}_1 \times \hat{\mathbf{v}}_2, \qquad
  \hat{\mathbf{v}}_2 = \frac{\mathbf{v}_2}{|\mathbf{v}_2|},
  ```

  the dihedral angle is

  ```math
  s = \operatorname{atan2}\left(\mathbf{m}_1 \cdot \mathbf{n}_2,\ \mathbf{n}_1 \cdot \mathbf{n}_2\right)
  ```

None of this affects the derivative bookkeeping below: $`\partial s/\partial \mathbf{R}_i`$ still has to be reconstructed the same way for every one of these definitions, since all three are functions of the same $`N-1`$ connecting vectors. What differs by CV type is only how many atoms feed those vectors, which fixes $`N`$ in the formulas that follow.

To fit this into PLUMED's generic "list of requested atoms with one derivative vector each", the constructor **duplicates every internal atom**, expanding the real $`N`$-atom list into an internal list of length $`2(N-1)`$:

```math
A_1,\ A_2,\ A_2,\ A_3,\ A_3,\ \ldots,\ A_{N-1},\ A_{N-1},\ A_N
```

Concretely, from `Torsion.cpp` (`ATOMS=a,b,c,d`):

```cpp
atoms.resize(6);
atoms[5]=atoms[3];   // d
atoms[4]=atoms[2];   // c
atoms[3]=atoms[2];   // c
atoms[2]=atoms[1];   // b
// final internal list: [a, b, b, c, c, d]
```

`Angle.cpp` (`ATOMS=i,j,k`) does the analogous thing for 3 atoms $`\to`$ internal list `[i, j, j, k]`. `Distance.cpp` (`ATOMS=i,j`) needs no duplication; 2 atoms is the trivial case.

`ANGLE` is supported only in its 3-atom form. Its 4-atom form (the angle between $`A_2-A_1`$ and $`A_4-A_3`$) is not a chain, has no duplication, and is rejected by the tool.

The colvar then calls `setAtomsDerivatives(param, vector)` **once per
internal parameter** (not once per unique atom):

```cpp
// Torsion, 3 connecting vectors d0, d1, d2:
setAtomsDerivatives(0,  dd0);   // parameter 0 -> A_1
setAtomsDerivatives(1, -dd0);   // parameter 1 -> A_2 (occurrence #1)
setAtomsDerivatives(2,  dd1);   // parameter 2 -> A_2 (occurrence #2)
setAtomsDerivatives(3, -dd1);   // parameter 3 -> A_3 (occurrence #1)
setAtomsDerivatives(4,  dd2);   // parameter 4 -> A_3 (occurrence #2)
setAtomsDerivatives(5, -dd2);   // parameter 5 -> A_4
```

`DUMPDERIVATIVES` dumps these **raw per-parameter vectors**, in parameter order, as consecutive 3-value blocks in `cv_derivs`. It does **not** pre-sum the two parameters belonging to the same internal atom.

---

## 4. Recovering per-atom derivatives (the general N-atom formula)

Summing the two parameters that map to each internal atom (undoing PLUMED's expansion) gives the total derivative per atom. For an $`N`$-atom chain CV, the number of internal parameters is $`2(N-1)`$, and:

```math
\begin{aligned}
\mathrm{atom}_1 &= \mathrm{param}_0 \\
\mathrm{atom}_k &= \mathrm{param}_{2k-3} + \mathrm{param}_{2k-2}
\quad (k = 2,\ldots,N-1,\ \text{internal atoms}) \\
\mathrm{atom}_N &= \mathrm{param}_{2N-3} \quad (\text{last atom})
\end{aligned}
```

This is self-consistent for every chain length PLUMED supports this way:

| CV type  | N | internal parameters | formula |
|----------|---|-----------------------|---------|
| DISTANCE | 2 | 2                     | $`\mathrm{atom}_1=\mathrm{param}_0,\ \mathrm{atom}_2=\mathrm{param}_1`$ (trivial 1:1) |
| ANGLE    | 3 | 4                     | $`\mathrm{atom}_1=\mathrm{param}_0,\ \mathrm{atom}_2=\mathrm{param}_1+\mathrm{param}_2,\ \mathrm{atom}_3=\mathrm{param}_3`$ |
| TORSION  | 4 | 6                     | $`\mathrm{atom}_1=\mathrm{param}_0,\ \mathrm{atom}_2=\mathrm{param}_1+\mathrm{param}_2,\ \mathrm{atom}_3=\mathrm{param}_3+\mathrm{param}_4,\ \mathrm{atom}_4=\mathrm{param}_5`$ |

**Why summation over the full parameter set is required.** A chain CV of $`N`$ atoms emits $`2(N-1)`$ raw parameters, not $`N`$. Any correct reconstruction must therefore consume every one of those $`2(N-1)`$ values and combine the two that correspond to the same atom. `slots_to_atoms()` computes this summation, generalized for any $`N`$ CV type.

---

## 5. Practical rule and code correspondence

For any chain-style CV (`DISTANCE`, `ANGLE`, `TORSION`, and equivalents), read $`2(N-1)`$ raw parameters and combine internal atoms per §4.

Where each step is implemented:

| Quantity / formula | Function | Module |
|---|---|---|
| $`2(N-1)`$ parameter count | `n_slots(n_atoms)` | `ForceCorrector.py` |
| §4's internal-atom summation | `slots_to_atoms(slots)` | `ForceCorrector.py` |
| Parsing `cv_derivs` into per-CV arrays | `read_cv_derivs(filename, cv_specs)` | `ForceCorrector.py` |
| $`f_k(t)`$ | `read_cv_forces(filename, ...)` | `src/utils.py` |
| $`\mathbf{F}_\mathrm{bias}^{i}(t) = \sum_k f_k(t)\, \partial s_k/\partial \mathbf{R}_i`$ | `compute_bias_forces(...)` | `src/ComputeBias.py` |
| $`\mathbf{F}_\mathrm{physical}(t) = \mathbf{F}_\mathrm{total}(t) - \mathbf{F}_\mathrm{bias}(t)`$ | `remove_bias(...)` | `src/ComputeBias.py` |
| CV atom count $`N`$ | `CVSpec.num_atoms` | `src/utils.py` |

For CLI/YAML usage and the full module layout, see
[`README.md`](README.md).
# GROMACS 2025.4 with GPU-accelerated GaMD v2.2

This repository is an **unofficial, modified distribution of GROMACS 2025.4**
that adds Gaussian accelerated molecular dynamics (GaMD), including a
high-performance CUDA path.

It is not an official GROMACS release and is not maintained or endorsed by the
GROMACS development team. Report problems with this fork in this repository,
not in the upstream GROMACS issue tracker.

## Upgrading from v2.1

Rebuild GROMACS from the `v2.2` tag before continuing a simulation. This release
fixes GPU trajectory synchronization, periodic virial and CMAP calculations,
and CPU nonbonded energy accumulation. The stage 4 training convention is
unchanged.

- **Restarting a run:** Keep the checkpoint and both GaMD restart files
  together. The loader now checks the training window and bias parameters
  before it updates the output files. Older builds cannot read the new
  version 4 training snapshots. See [Restart and continuation](#restart-and-continuation).
- **Checking an older trajectory:** If you used CUDA Graphs, verify that
  frames written between host updates match their reported steps before
  reweighting. For fixed-bias analysis, use only
  [stage 5 frames matched by MD step](#select-frames-for-fixed-bias-reweighting).
- **Handling low force weights:** If an older run clipped a weight during
  training, retrain with v2.2. Production now stops when an active boost's
  raw force weight falls below 0.01. Do not reuse clipped production samples.

## Upgrading from v1.1

- GaMD is enabled only by `gamd = yes` in the MDP file. The `GMX_USE_GAMD`
  environment variable is no longer read, so a TPR prepared without
  `gamd = yes` runs as plain MD. Regenerate such TPR files with this build's
  `gmx grompp`.
- Every GaMD run, including `-update cpu`, requires `integrator = md` and
  `nstcalcenergy = 1`. Other integrators, other `nstcalcenergy` values, and
  `mdrun -rerun` are rejected before dynamics.
- The Git history changed in v2.1. If you cloned the repository before
  v2.1, make a fresh clone instead of using `git pull`. The `v1.1` tag
  remains available.

## What this version provides

- GaMD total-potential, dihedral, and dual-boost modes.
- An automatic GPU-resident GaMD path selected with `-update gpu`.
- GPU force correction, device-side scale evaluation, resident energy and
  global histories, buffered GaMD output, and eligible CUDA Graphs.
- NVT simulations and C-rescale NPT simulations with isotropic or
  semiisotropic pressure coupling.
- Checkpoint-aware GaMD restart files and deterministic reconciliation of GaMD
  text output after continuation.


## Supported production target

The validated high-performance configuration is:

- Linux, mixed precision, and an NVIDIA CUDA build.
- One PP rank and one GPU: `-ntmpi 1`.
- GPU nonbonded, PME, bonded, and update tasks.
- No domain decomposition, separate PME rank, or multiple time stepping.
- `nstfout = 0` because corrected-force trajectory output is not implemented.
- No pressure coupling, or C-rescale with `isotropic` or `semiisotropic`
  coupling.

Unsupported GPU-update combinations fail before dynamics instead of silently
falling back to a different GaMD algorithm.

## Installation

### Requirements

- CMake 3.28 or newer.
- A C++17 compiler supported by GROMACS 2025.4.
- CUDA Toolkit 12.1 or newer for the GPU-resident path.
- An NVIDIA driver compatible with the selected CUDA Toolkit.
- FFTW single-precision libraries, or permission for CMake to download and
  build FFTW automatically.

The complete upstream build documentation remains available in
[`docs/install-guide/index.rst`](docs/install-guide/index.rst).

### Recommended CUDA build

The following installs into the default prefix `/usr/local/gromacs`:

```bash
git clone --branch v2.2 https://github.com/math-diff/gromacs-gamd.git
cd gromacs-gamd
mkdir build
cd build
cmake .. \
  -DGMX_GPU=CUDA \
  -DGMX_BUILD_OWN_FFTW=ON

make -j 8
make install

source "/usr/local/gromacs/bin/GMXRC"
gmx --version
```

## Quick start

Start from a conventionally minimized and equilibrated GROMACS system. GaMD
does not replace normal system preparation or force-field validation.

### 1. Enable GaMD in the MDP file

Add the following settings to the MDP file used to create the GaMD TPR:

```ini
integrator    = md
gamd          = yes
nstcalcenergy = 1
nstfout       = 0
```

Keep the remaining thermostat, constraints, cutoffs, output cadence, and other
simulation settings appropriate for the physical system.

### 2. Create `gamd.in`

`gamd.in` is read by `mdrun` from its **current working directory**. It is not
embedded into the TPR by `grompp`.

The following is an illustrative fresh dual-boost setup. Stage lengths are MD
steps, not picoseconds, and must be chosen for the system and protocol rather
than copied blindly.

```text
igamd 3
irest_gamd 0
iE 1
iEP 1
iED 1
ntcmdprep 200000
ntcmd 1000000
ntebprep 200000
nteb 1000000
ntave 50000
reweight_nst 50
para_nst 50
sigma0P 6.0
sigma0D 6.0
```

The parser is strict: duplicate keys, unknown keys, invalid values, and
unexpected trailing tokens are rejected. Blank lines and lines beginning with
`#` or `;` are allowed.

### 3. Build the TPR

```bash
gmx grompp \
  -f gamd.mdp \
  -c equilibrated.gro \
  -p topol.top \
  -o gamd.tpr
```

Use `-t` and `-n` as needed for the normal GROMACS preparation workflow.

### 4. Run the high-performance GPU path

Run from the directory containing both `gamd.tpr` and `gamd.in`:

```bash
gmx mdrun \
  -s gamd.tpr \
  -deffnm gamd \
  -ntmpi 1 \
  -ntomp 8 \
  -pin on \
  -nb gpu \
  -pme gpu \
  -bonded gpu \
  -update gpu
```


Confirm the selected path in `gamd.log`:

```bash
grep -E "GaMD execution mode|CUDA Graph eligibility" gamd.log
```

A supported run reports:

```text
GaMD execution mode: GPU resident.
CUDA Graph eligibility enabled automatically for GPU-resident GaMD.
```


With host-only energy terms (for example `DispCorr = EnerPres`, an umbrella
potential, or the PME background correction for a system with net charge),
the GPU still updates coordinates. The host computes
the force weights from the complete potential every step. These steps do
not use deferred energy output or CUDA Graph replay. Leave
`GMX_GAMD_GPU_ENERGY_SHADOW` unset in this case.

## GaMD modes and stages

### Boost modes

| `igamd` | Boost mode |
| ---: | --- |
| `1` | Total-potential boost |
| `2` | Dihedral boost |
| `3` | Dual boost: total potential plus dihedral |

Keep `igamd` and the legacy `iE` setting unchanged across a restart.
For each enabled boost, supply the same threshold policy and sigma limit
used for training. The policy is `1` (lower bound) or `2` (try the upper
bound). Sigma limits are in kcal/mol and are converted to kJ/mol internally.

- `igamd 1`: supply `iEP` and `sigma0P`. You may omit `iED` and `sigma0D`.
- `igamd 2`: supply `iED` and `sigma0D`. You may omit `iEP` and `sigma0P`.
- `igamd 3`: supply both pairs.

`iE` must be `1` or `2`; it does not override `iEP` or `iED`.

### Adaptive stages

For `irest_gamd 0`, one simulation advances through five stages:

| Stage | Step interval | Behavior |
| ---: | --- | --- |
| 1 | `step <= ntcmdprep` | Conventional-MD preparation |
| 2 | `ntcmdprep < step <= ntcmd` | Conventional-MD statistics |
| 3 | `ntcmd < step <= ntcmd + ntebprep` | Boost preparation |
| 4 | `ntcmd + ntebprep < step <= ntcmd + nteb` | Boost statistics and adaptive parameters |
| 5 | `step > ntcmd + nteb` | Production with the trained parameters |

The planned run must extend beyond `ntcmd + nteb` to contain production
sampling. `ntcmdprep`, `ntcmd`, `ntebprep`, and `nteb` must all be multiples of
`ntave`, with:

```text
0 <= ntcmdprep < ntcmd
0 <= ntebprep  < nteb
ntave >= 2
```

`reweight_nst` must be positive. `para_nst = 0` disables parameter-history
output; a positive value selects its step interval.

Training needs at least two samples per window and a positive trained force
constant for each requested boost before production. A new adaptive run
cannot start after the first statistics sample. Use the matching checkpoint
to continue training; use a trained snapshot to start a new production run.

### When a force weight falls below 0.01

In stages 3 and 4, the bias follows the tangent to the quadratic at this
limit. The weight stays at 0.01, and the reported energy has the correct
slope. In dual mode the resulting dihedral bias feeds the outer boost.

Stage 5 stops instead of accepting a clipped weight. The GPU rejects the
uncommitted batch at the next host check, including before a trajectory
frame or checkpoint. The diagnostic identifies the first offending step.
Check the training distribution and parameters before restarting. Do not
reuse samples from an older run that reported a clipped production weight.
If the previous training encountered the floor, retrain with this version
for a consistent energy history.

## NPT with C-rescale

The GPU-resident path supports only C-rescale with isotropic or semiisotropic
coupling. All other pressure-coupling algorithms and types are unsupported for
`-update gpu` GaMD.

Isotropic example:

```ini
pcoupl          = C-rescale
pcoupltype      = isotropic
nstpcouple      = 100
tau-p           = 5.0
compressibility = 4.5e-5
ref-p           = 1.0
```

Semiisotropic example:

```ini
pcoupl          = C-rescale
pcoupltype      = semiisotropic
nstpcouple      = 100
tau-p           = 5.0
compressibility = 4.5e-5 4.5e-5
ref-p           = 1.0 1.0
```

These pressure values are examples, not universal recommendations. Use values
appropriate for the simulated system. On a pressure-coupling step, the current
GaMD-corrected virial is staged for C-rescale; CUDA Graph replay continues on
eligible intervening steps.

The GPU path stages data for thermostat sampling and center-of-mass removal
at their configured intervals, independently of `nstlog` and `nstenergy`.
Changing the output frequency does not change when these operations run.
Coordinate and velocity output waits for the corresponding GPU update,
even when energy reporting is deferred.

## Select frames for fixed-bias reweighting

1. **Select stage 5 first.** `gamd-reweight.dat` includes training records
   from stages 3 and 4. In a continuous `irest_gamd 0` run, keep steps
   strictly greater than `ntcmd + nteb`. For example, if training ends at
   step 30, step 31 is the first production step. With `irest_gamd 1`,
   production begins at the actual switch step or the start of the new
   segment. Earlier training rows can still be present after a switch.
2. **Match the MD step**, not the row number. Use only steps present in
   both the trajectory and column 2 of `gamd-reweight.dat`. For dual boost,
   add columns 8 and 9 to obtain the total applied bias in kcal/mol.
3. **Use `gamd-para.dat` to inspect training.** Its stage is column 3,
   its energies are in kJ/mol, and its parameters include the update at
   the end of that step. For example, step 30 uses the bias from before
   its update; the new parameters apply at step 31. If `para_nst` exceeds
   one, the previous row need not describe the previous step. Read the
   actual applied bias from `gamd-reweight.dat` instead of reconstructing
   it from the parameter history.

## Restart and continuation

GaMD files use fixed names in the current working directory. Use a separate
directory for each independent simulation or replica.

### Continue an interrupted segment

Keep the matching GROMACS checkpoint and all GaMD files together, then use the
normal GROMACS continuation command in the same directory:

```bash
gmx mdrun \
  -deffnm gamd \
  -cpi gamd.cpt \
  -append \
  -ntmpi 1 \
  -ntomp 8 \
  -pin on \
  -nb gpu \
  -pme gpu \
  -bonded gpu \
  -update gpu
```

Do not manually concatenate `gamd-reweight.dat` or `gamd-para.dat`. The restart
loader reconciles those files with the saved GaMD step and prevents duplicate
rows after continuation. A checkpoint continuation needs a compatible
GaMD snapshot even with `-noappend`. An exact saved step takes precedence
over an older candidate. A legacy training snapshot saved before accounting
for a sample must replay that very step. If only an incomplete earlier row
survives, restore the intact text file rather than guessing its missing digits.
Keep the final newline on every restart field. An incomplete numeric field
invalidates that candidate even if its remaining digits parse as a number.
Version 1 lacks partial-window statistics. During a statistics stage, resume
v1 training at the first sample of a window or use a newer, matching snapshot.
When resuming training, the window count must agree with the saved step,
the mean of a nonempty window must lie within the observed energy range,
and the sum of squared deviations (M2) must be zero for zero or one sample.
The reader also checks the force constants used for same-step replay and
checks trained thresholds and constants against the saved statistics when
they determine the bias. If a snapshot fails validation, checkpoint recovery
tries a compatible backup before changing either text file. If none is
available, restore a matching checkpoint and snapshot rather than editing
individual numbers.

All reweighting values must be finite. In `gamd-para.dat`, NaN is valid only
in the columns of a disabled boost. A damaged checkpoint row can be regenerated;
an earlier damaged row needs an intact copy.

For an ordinary checkpoint continuation, keep the original `irest_gamd` setting.
If you explicitly switch a training checkpoint to production with
`irest_gamd 1`, the engine checks the new production weights before replacing
the training rows at that step. Earlier complete rows are retained. The new
parameter and reweight rows follow the production output intervals.

For GPU-resident continuation, the engine can recover a stale half-step
kinetic energy from checkpoint velocities. If the preceding step removed
center-of-mass motion or rescaled the box, it keeps the saved kinetic tensor
because it was sampled before those operations. Previously written trajectory
frames are unchanged. For runs made before the graph output synchronization
fix, verify frames written between host updates before using them for
reweighting. A constant shift of the frame numbers cannot correct variable lag.

### Start a new production segment from trained GaMD statistics

Use a **clean output directory** containing:

- A production TPR prepared by the normal GROMACS continuation workflow.
- The completed equilibration/adaptive `gamd-restart.dat`.
- A production `gamd.in` with `irest_gamd 1`.

The stage counters may be omitted in production-restart mode because their
provenance is loaded from the restart file. A minimal dual-boost production
input is:

```text
igamd 3
irest_gamd 1
iE 1
iEP 1
iED 1
reweight_nst 50
para_nst 50
sigma0P 6.0
sigma0D 6.0
```

Follow the [boost-mode matching rules](#boost-modes) above. Do not copy old
`gamd-reweight.dat` or `gamd-para.dat` into a new
production directory unless they belong to the same checkpoint continuation.

For an adaptive run ending exactly at `ntcmd + nteb`, use the version-4
snapshot written by this build. It contains the final sample and the bias
needed to replay that step during a checkpoint continuation. Older executables
that only understand versions 1–3 cannot read it. Production and preparation
snapshots are still version 3.

If the old executable stopped at that boundary, continue from the matching
checkpoint with `irest_gamd 0` for at least one more step before transferring
the parameters. This finishes the last update missing from a step-start file.

### Restart files

| File | Purpose |
| --- | --- |
| `gamd-restart.dat` | Current committed GaMD statistics and parameters |
| `gamd-restart-prev.dat` | Backup for checkpoint recovery; intermediate stage exports preserve the matching snapshot |
| `gamd-restart.dat.tmp` | Temporary file used during atomic replacement; it is not the primary restart input |

Keep `gamd-restart.dat` and `gamd-restart-prev.dat` with the matching `.cpt`
when moving or archiving a running simulation.

## Output files

| File | Contents |
| --- | --- |
| `gamd-reweight.dat` | Unboosted energies and the weights and biases applied at that step (stages 3–5); energies in kcal/mol |
| `gamd-para.dat` | Stage and parameters after that step's statistics update; energies in kJ/mol |
| `gamd-restart.dat` | Restartable GaMD statistics and trained parameters |
| `gamd-restart-prev.dat` | Previous restart commit for interruption recovery |
| `gamd.log`, `gamd.edr`, `gamd.xtc`, `gamd.cpt`, etc. | Standard GROMACS output selected by `-deffnm gamd` |

The GaMD-specific filenames are fixed and are not renamed by `-deffnm`.

## Current limitations

- The GPU-resident production path is CUDA mixed precision only.
- Use exactly one PP rank (`-ntmpi 1`) and one GPU.
- Domain decomposition, separate PME ranks, MTS, and multi-GPU GaMD are not
  supported by the validated path.
- GPU-update GaMD requires `-nb gpu -pme gpu -bonded gpu -update gpu`.
- Corrected force trajectory output is unavailable, so `nstfout` must be zero.
- GPU update supports isotropic and semiisotropic C-rescale for NPT.
- Shell relaxation and flexible constraints are not supported with GaMD.
- Run replicas independently, without `-replex`. Replica exchange needs
  cross-replica energies when the bias parameters differ.
- With an applied electric field, use only dihedral GaMD (`igamd 2`) or
  disable GaMD. Total and dual boosts would also scale the external force
  even though it contributes no potential to the boost calculation.
- Set `free-energy = no`. Alchemical derivatives and foreign-state energies
  do not include GaMD, so combining the two methods is rejected.
- The resident kinetic-history implementation supports at most two
  temperature-coupling groups.

### Scientific-definition note

As in v2.1, the GaMD "dihedral" boost group contains proper periodic,
Ryckaert-Bellemans/Fourier, and CMAP energy and forces. CPU and GPU paths use
the same definition, but this is not numerically identical to an Amber-style
proper-dihedral-only partition for a topology that contains CMAP terms.

Do not reuse `gamd-restart.dat` statistics between implementations or versions
that use different energy partitions. Validate the chosen definition for the
force field and scientific protocol before production use.

## Troubleshooting

### `gamd.in` was not found

Run `mdrun` from the directory that contains `gamd.in`, or copy the file into
the intended run directory. Supplying `gamd = yes` to `grompp` does not embed
the text file in the TPR.

### A fresh run found existing GaMD files

Use a clean directory for an independent run. Existing GaMD output is accepted
only when it can be matched safely to a checkpoint continuation.

### The log reports `CPU reference`

`-update cpu` intentionally selects the CPU-reference GaMD path. Use the full
GPU command shown above to request the resident path.

### The run does not reach production

Ensure the final MD step is greater than `ntcmd + nteb`. The program emits a
warning when the planned run ends before stage 5.

### Moving between CPU and GPU runs

CPU SIMD kernels now accumulate cluster and self contributions in double
precision for a single energy group, and use double-precision bins and
reduction for multiple energy groups. This also affects ordinary MD.
Older CPU runs, especially with multiple `energygrps` or few nonbonded
threads, may have trained on shifted energies. The temperature coupling
groups (`tc-grps`) do not select the energy accumulator.
Compare the same checkpoint before transferring those parameters. If the
shift materially changes the boost, retrain using the intended configuration.

### Restart saved-step mismatch

Keep the GROMACS `.cpt`, `gamd-restart.dat`, and
`gamd-restart-prev.dat` from the same run together. Do not mix restart files
from different replicas or production segments.

## Citation, license, and support

Please cite both GROMACS and the GaMD method when using this software in
research. 
The original GaMD method is described in:

- Miao, Y.; Feher, V. A.; McCammon, J. A. *Gaussian Accelerated Molecular
  Dynamics: Unconstrained Enhanced Sampling and Free Energy Calculation.*
  Journal of Chemical Theory and Computation (2015).
  [DOI: 10.1021/acs.jctc.5b00436](https://doi.org/10.1021/acs.jctc.5b00436)

This derived work is distributed under the GNU Lesser General Public License,
version 2.1 or later. See [`COPYING`](COPYING) and [`AUTHORS`](AUTHORS).

For questions or bug reports specific to this fork, open an issue at
<https://github.com/math-diff/gromacs-gamd/issues>.

Author Email：yuefeng_yang@mail.ustc.edu.cn

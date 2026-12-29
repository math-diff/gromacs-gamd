.. _gamd-downstream:

Gaussian accelerated molecular dynamics (GaMD)
==============================================

This extension to GROMACS 2025.4 implements total-potential, dihedral and
dual-boost GaMD. This chapter describes how to select a boost, interpret
its output and resume a simulation. For the implementation, see
:doc:`../../dev-manual/gamd-upstream`.

The original method is described by Y. Miao, V. A. Feher, and J. A. McCammon,
*Journal of Chemical Theory and Computation* **11**, 3584--3595 (2015),
`doi:10.1021/acs.jctc.5b00436 <https://doi.org/10.1021/acs.jctc.5b00436>`_.
The implementation-specific component and safety policies are documented below.

Bias and force definition
-------------------------

For energy component :math:`V`, threshold :math:`E`, and non-negative force
constant :math:`k`, the bias is

.. math::

   B(V;E,k) = \begin{cases}
       \tfrac12 k(E-V)^2, & V < E,\\
       0, & V \ge E.
   \end{cases}

The corresponding raw force weight below the threshold is
:math:`s=1-k(E-V)` and is one above the threshold. Energies are in kJ/mol and
:math:`k` is in inverse kJ/mol. Training applies a lower limit to this weight,
as described under `Force-weight limit`_. Production applies it unchanged.

``igamd=1`` boosts the total potential, ``igamd=2`` boosts the dihedral
component, and ``igamd=3`` applies the following ordered dual boost:

.. math::

   B_D &= B(V_D; E_D, k_D),\\
   B_P &= B(V_P+B_D; E_P, k_P),\\
   V^* &= V_P + B_D + B_P,\\
   \mathbf F^* &= s_P\mathbf F_P + s_P(s_D-1)\mathbf F_D.

Here :math:`\mathbf F_P` is the complete unbiased force, including the
dihedral contribution; :math:`\mathbf F_D` is the force of the selected
component. Applying the second term to a force that already excludes
:math:`\mathbf F_D` would be incorrect.

The present component is the sum of ``F_PDIHS``, ``F_RBDIHS``, ``F_FOURDIHS``,
and ``F_CMAP``. It is not Amber's proper-dihedral-only partition. Changing this
partition changes both the bias and the meaning of saved statistics, and needs
separate scientific validation and restart versioning.

Force-weight limit
~~~~~~~~~~~~~~~~~~

Let :math:`d=E-V`, :math:`s_{min}=0.01` and :math:`a=1-s_{min}`. In stages 3
and 4, when :math:`kd>a`, the applied weight is :math:`s_{min}` and the bias is

.. math::

   B_{\mathrm{train}}(V) = a \left(d-\frac{a}{2k}\right).

This is the tangent at :math:`d=a/k`. Both energy and first derivative match
the quadratic there. Apply this rule independently to each active component,
including the inner dihedral bias before computing the total-potential bias.
Earlier builds clipped the force alone; training samples that hit the limit
are not equivalent across this change.

Stage 5 applies the quadratic and its raw weight without a limit. The weight
reaches zero at the trained :math:`V_{\min}` if :math:`k_0=1` in lower-bound
mode, and for every :math:`k_0` in upper-bound mode. Values near zero are
therefore part of a normal production, in particular for small systems.

Where the weight of a single boost is negative, the biased energy lies
:math:`s^2/(2k)` above its minimum and the force drives :math:`V` back up. In
dual mode the same holds for :math:`V_P+B_D` and :math:`s_P`. The dihedral
force is scaled by the product :math:`s_P s_D`, so its direction depends on
both weights.

Force, virial and recorded bias derive from the same potential for every
weight. Negative weights therefore do not by themselves invalidate
reweighting. Its accuracy still depends on the sampling and on the
distribution of the bias, in particular for the second-order cumulant
expansion.

Rare small excursions are expected. Frequent negative weights show that
training missed part of the relevant energy range and should be repeated with
more sampling. Each ``mdrun`` run warns once for each boost if a production
weight falls below -0.01. In the GPU-resident path the reported step can be
later than the first such step. ``gamd-reweight.dat`` holds one record every
``reweight_nst`` steps and can miss short excursions.

Statistics and stages
---------------------

Each averaging window uses Welford accumulation of count, mean, and M2. The
standard deviation is the population value ``sqrt(M2/count)``, not the sample
estimate with ``count-1``. Min/max and cumulative counts are stored separately.
An empty window does not replace previous statistics; a one-sample window has
zero deviation. Degenerate energy ranges retain the previous threshold and
force constant.

For lower-bound mode, ``E=Vmax`` and

.. math::

   k_0=\min\left(1,\frac{\sigma_0}{\sigma_V}
                    \frac{V_{\max}-V_{\min}}{V_{\max}-V_{\rm avg}}\right),
   \qquad k=\frac{k_0}{V_{\max}-V_{\min}}.

Upper-bound mode first evaluates

.. math::

   k_0=\left(1-\frac{\sigma_0}{\sigma_V}\right)
       \frac{V_{\max}-V_{\min}}{V_{\rm avg}-V_{\min}}.

If ``0 < k0 <= 1``, it uses ``E=Vmin+(Vmax-Vmin)/k0``; otherwise it falls back
to the lower-bound calculation. The implementation retains its existing
``1e-6`` denominator/variance guards. ``iEP`` and ``iED`` select the component
threshold policies. The legacy ``iE`` field remains validated and recorded for
compatibility; it does not override those component selections.

The five stages are conventional preparation, conventional statistics, boost
preparation, boosted statistics, and fixed-parameter production. The two
preparation stages do not update statistics. In stage four, the total-potential
statistics use :math:`V_P + B_D + B_P`, while the dihedral statistics use
:math:`V_D`. A disabled component contributes zero bias. Thresholds update at
the conventional-statistics boundary and during stage four. ``irest_gamd=1``
resumes initialized parameters in production.

Input, output, and continuation
-------------------------------

Set ``gamd = yes`` in the MDP used by ``grompp``. This TPR flag is the only
switch that enables GaMD; there is no environment-variable alternative, so a
TPR written without it, including one from an unmodified ``grompp``, must be
regenerated with this branch. The TPR currently stores only the activation
flag; detailed parameters are read from ``gamd.in`` in the ``mdrun`` working
directory. Preserve that file together with the TPR.

The strict legacy parser rejects unknown/duplicate keys, missing values,
trailing non-comment tokens, invalid ranges, and unaligned averaging windows.
Input and restart snapshots share stage validation: ``ntave`` must be positive,
training requires at least two samples per window, stage lengths must be
ordered and window-aligned, and ``ntcmd + nteb`` must fit
in a signed 64-bit step counter. Invalid restart windows are rejected.
With ``irest_gamd=1``, stage controls in ``gamd.in`` may still be omitted or zero;
the validated restart supplies their stored values. Entering production
requires a positive force constant for every enabled component.
The legacy ``debug`` key must be 0 or 1. It is only echoed in the logged
parameter summary and enables no diagnostics; those use the environment
variables described below.
``sigma0P`` and ``sigma0D`` are provided in kcal/mol and converted to kJ/mol.
On continuation or transfer to production, match ``igamd``, the legacy ``iE``
and the settings of each active boost: ``iEP`` and ``sigma0P`` in modes 1 and 3,
``iED`` and ``sigma0D`` in modes 2 and 3. Settings of an inactive boost can be
omitted even when the training input specified non-default values.

For fixed-bias reweighting, select stage 5 before matching frames by MD
step (column 2). In an uninterrupted adaptive run this means
``step > ntcmd + nteb``. With ``irest_gamd=1``, start at the actual switch to
production, including the replayed step when switching at a checkpoint.
Earlier rows can belong to training. Use only steps present in both the
trajectory and ``gamd-reweight.dat``. This file reports the bias applied
at that step in kcal/mol from stage 3 onward. For dual boost, sum the
two bias columns (8 and 9).

``gamd-para.dat`` records the stage (column 3) and the parameters **after**
the step's statistics update. Its energies are in kJ/mol. During training
those parameters can differ from the ones used to compute the same step's
forces. With sparse parameter output the preceding row can also be several
steps old.

The reader accepts versions 1--4. A version-1 snapshot lacks partial-window
statistics. Within a statistics stage it can resume training only on the
first sample of a window. When resuming training, each active window must
contain ``(saved_step - 1) % ntave`` samples for a step-start snapshot (v1--v3)
or ``saved_step % ntave`` samples for a completed step (v4). The preparation
stages have empty windows. A nonempty window mean must be within the
sampled range. Its sum of squared deviations must be zero for zero or one
sample. Fixed-parameter production does not resume a training window.
The reader checks each trained threshold, ``k0`` and ``k`` using the same
threshold policy as training, including the upper-bound fallback. A
degenerate window retains the earlier bias. Each restart data line needs
a terminating newline so a truncated force constant cannot be accepted as
a shorter number.

Production and preparation snapshots still
use version 3. Statistics stages write version 4: the statistics include the
saved step, while ``replay_bias`` records the thresholds and force constants
used to compute its forces. Continuing from the matching checkpoint reuses
those parameters without counting the sample twice. Starting production with
``irest_gamd=1`` uses the updated statistics directly. A version-4 snapshot
requires a reader that understands this field.

Older step-start snapshots cannot supply a missing final sample. To finish
training from such a file, continue the original run with its matching
checkpoint and ``irest_gamd=0`` through the first production step before
exporting the resulting restart. The parser rejects duplicate or unknown
fields, trailing non-comment tokens, invalid values and missing required fields.
Each candidate is parsed into a complete snapshot before selection; a malformed
current file can only be replaced by a validated backup matching the checkpoint.
A valid matching current file does not depend on an unused older backup.
The native startup mode distinguishes a new segment from a checkpoint
continuation. A continuation requires a snapshot even in an empty output
directory. Exact matches take precedence. A one-step lag is admissible only
if no statistics update is pending; a legacy adaptive step must be replayed
from its matching checkpoint before proceeding or transferring parameters.
The reader validates parameters, statistics, window state and saved step.
It reconciles each text file independently, retaining valid rows and
regenerating a missing or torn row when the saved step is replayed.
If a checkpoint is deliberately switched from training to production, its
old training rows no longer describe the applied bias. The first production
step validates its weights before replacing those rows at the configured
output intervals. A weight failure leaves the training records intact.

A complete output row ends with a newline and has finite numeric fields.
Only the seven parameter columns of an inactive boost may contain NaN.
An invalid or incomplete row with a known step before the replay step
requires an intact copy of that row. Restore the file before continuing
if no complete copy remains. Whitespace after column 2, including a newline,
identifies a complete step number. If the file ends inside that number,
the reader discards the ambiguous fragment.

The optional ``# reweight_before_saved_step`` comment records the last weight
step written strictly before ``saved_step``, or ``-1`` if there was none.
On continuation, a missing record at that step triggers a warning. The saved
step itself can be replayed or replaced when switching to production.
Older readers ignore the comment. If it is absent or invalid, the reader
estimates the previous step from the saved interval and stage. This estimate
can be inaccurate after a nonzero start or a change to ``reweight_nst``.
This diagnostic does not check the entire history or stop the simulation.

Stage exports preserve the snapshot paired with the latest native checkpoint
in ``gamd-restart-prev.dat`` until the next checkpoint replaces it.
Counters and their text formatting are 64 bit.
Reconciliation checks the stream error state as well as flushing and syncing;
a failed write stops replacement and preserves the original output file.

GPU production can buffer text/energy histories until a host consumer needs
them. This changes when rows are physically written, not their logical step
numbers or configured ``reweight_nst`` / ``para_nst`` cadence.
The fixed batch capacity is 4096 samples. A full batch forces host staging
before another deferred sample is recorded, including during CUDA Graph replay.
This also applies when ``nstenergy`` and ``nstlog`` exceed the batch capacity.
Thermostat sampling and center-of-mass removal follow ``nsttcouple`` and
``nstcomm``, not the file output intervals. The first step after restart
refreshes the half-step kinetic history. Deferred NPT enthalpy
uses the completed total energy and the reference-pressure pV for each box.
Trajectory output waits for the GPU update that produced the requested
coordinates and velocities. This wait does not force a flush of the energy
batch. Match the trajectory and bias records using their common step numbers.

Supported execution
-------------------

Unsupported configurations are rejected once, before dynamics. All GaMD
execution modes require ``integrator = md``, ``nstcalcenergy = 1`` (the bias
uses the raw energies of the current step), and one PP rank without domain
decomposition. Shell relaxation and flexible constraints require multiple
force evaluations per step and are unsupported. Alchemical free-energy
perturbation is rejected because neither the derivatives nor the foreign
energies include the bias. MTS and ``mdrun -rerun``
are rejected. Run independent replicas without replica exchange: different
bias parameters require cross-replica energies, which are not computed.
An applied electric field adds force without contributing to the potential.
It is supported with ``igamd=2`` but not with total or dual boosts.
CPU update does not provide a distributed GaMD energy/force reduction. The CPU reference path is
selected with ``-update cpu``. Single-rank CPU runs may still use the engine's
DD-style atom ordering; their local periodic-boundary information and atom
mapping remain in use.
The validated GPU-resident target uses CUDA mixed precision and one GPU, with
``-nb gpu -pme gpu -bonded gpu -update gpu``. It requires ``nstfout=0`` and does
not support DD, separate PME ranks, MTS, more than two temperature-coupling
groups, or the single-rank DD-style atom ordering requested with
``GMX_DD_SINGLE_RANK=1``. The supported pressure modes are NVT and C-rescale
isotropic/semiisotropic NPT. GPU update itself rejects virtual sites, Ewald
surface correction and orientation restraints, and PME rejects screw PBC.
Topologies with ``F_FOURDIHS`` or perturbed dihedrals are rejected at the start
of the run, when the GPU listed-force buffers are set up. Coupling steps stage
the current corrected virial and required globals; eligible intervening steps
retain the resident/CUDA Graph path. Other builds/workloads are not implied to
be supported.

If a contribution to the potential is computed on the host (for example a
dispersion correction, an umbrella potential, or the uniform-background
correction for non-neutral PME), GPU update remains enabled.
The complete host energy determines the weights for both the force correction
and the virial. Those steps require host staging and cannot defer samples or
replay the GPU graph.

Diagnostic configuration
------------------------

Explicit numeric diagnostic environment variables use the existing GROMACS
strict converters. Empty, non-numeric, trailing-text, overflow, and non-finite
force override values are errors rather than implicit zeroes. Integer debug
indices and steps also use checked conversion. These switches select optional
diagnostics; production mode selection remains automatic. All diagnostic
variables, including ``GMX_GAMD_GPU_DIH_SHADOW`` and
``GMX_GAMD_GPU_ENERGY_SHADOW``, are read once when ``mdrun`` starts. With
``-update cpu`` the GPU dihedral shadow does not support DD-style atom ordering
or virtual sites; such runs stop before dynamics. The energy shadow requires
GPU bonded forces, full GPU PME on the PP rank and no host-only energy terms.
For a mixed workload, leave the energy shadow unset; the dihedral and force
comparisons remain available. With CPU update and GPU bonded forces, the
one-time force comparison waits for the first step that actually changes the
force weights. An unbiased preparation step does not consume this check.

GaMD information messages and successful CPU/GPU shadow comparisons use the
standard simulation logger. With ``-deffnm run`` they are recorded in
``run.log``; warnings use the configured warning output as well. Scripts that
verify a shadow comparison should read the simulation log. Input, numerical
and requested-file errors still report their cause and terminate the run.

Force overrides are read once on first GaMD use and shared by CPU and CUDA.
They only affect GaMD-enabled simulations. The current-step force correction
applies the requested weights once to forces and virial; the integration loop
and individual bonded kernels do not apply them again. Forced diagnostics use
immediate output so a buffered-output flush cannot repeat the current record.
On CUDA, final-force diagnostic output uses the existing shadow-force transfer
to read the corrected device forces. These diagnostic transfers can add cost.

``GMX_GAMD_DIH_FORCE_DEBUG_FILE`` and ``GMX_GAMD_DIH_FORCE_DEBUG_STEP`` request
one dihedral force snapshot. Its value is ``scaleP * scaleD * F_dihedral``, the
dihedral contribution to the corrected total force. ``F_dihedral`` uses the
dihedral/CMAP partition defined above. Rows are written once in ascending,
zero-based topology atom order on both CPU and GPU. The optional
``GMX_GAMD_DIH_FORCE_DEBUG_BEGIN`` and ``GMX_GAMD_DIH_FORCE_DEBUG_COUNT`` select
that topology range; the defaults are zero and all remaining atoms.

GPU snapshots read the existing device dihedral-force buffer at the selected
step. They work without enabling the full GPU shadow comparison. Host staging
is requested for that step so the snapshot uses its current force weights.

``GMX_GAMD_FORCE_DEBUG_FILE`` retains the final-force dump in its current force
buffer's atom order. Explicit requests for either file report open, write,
flush, or close errors instead of silently disabling output.

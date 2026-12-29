.. _gamd-upstream-review:

GaMD implementation in GROMACS
==============================

The GaMD module corrects the forces for the current coordinates before
integration. It uses the same bias function for CPU and CUDA execution.
The critical ordering rule is that a sample uses the parameters in effect
at the start of its step. Any statistics update affects the next step.

For the equations, input parameters and supported configurations, see
:doc:`../reference-manual/special/gamd`.

Module layout
-------------

The implementation lives in ``src/gromacs/applied_forces/gamd/``.
``MDModules`` owns one ``GaMDMDModule`` per simulation. The module owns the
runtime, diagnostics and optional GPU executor.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Source
     - Responsibility
   * - ``gamdmath.h``, ``gamdmath.cpp``
     - Evaluate bias energies and force weights, update window statistics
       and derive thresholds and force constants.
   * - ``gamdcontroller.cpp``
     - Select the stage, prepare each step and account for each sample once.
   * - ``gamdinput.cpp``, ``gamdfileio.cpp``
     - Parse the run parameters, read and write restart snapshots, and
       reconcile text output with the checkpoint.
   * - ``gamdexecution.cpp``, ``gamddihedralforces.cpp``
     - Select the execution mode, apply the force correction and reconstruct
       the dihedral contribution on the CPU when needed.
   * - ``gamdgpu.cpp``, ``gamdgpu.cu``, ``gamd_scale_gpu.cu``
     - Manage device buffers and events, reduce energy terms, apply the
       correction and record samples for deferred output.
   * - ``gamddiagnostics.cpp``, ``gamdforceshadow.cpp``
     - Compare CPU and GPU results and write requested force snapshots.

From input to force correction
------------------------------

#. **Select an execution mode.** The TPR flag enables GaMD.
   ``selectGaMDExecutionMode`` checks the simulation workload and selects
   ``Disabled``, ``CpuReference`` or ``GpuResident``. The GPU executor checks
   topology-dependent restrictions when it binds the listed-force buffers.
   The supported modes use one PP rank without domain decomposition.
#. **Prepare the step.** ``GaMDRuntime::prepareStep`` loads ``gamd.in`` and
   any required restart state on first use. A ``GaMDStepPlan`` carries the
   MD step, the bias parameters and the decision to stage data on the host.
#. **Evaluate the bias.** The correction in ``mdlib/sim_util.cpp`` runs
   after the raw force and energy contributions are available.
   ``evaluateGaMDBias`` returns a ``GaMDStepResult`` with two input energies,
   two biases and two raw force weights. In dual mode, the dihedral bias is
   added to the total potential before the total-potential bias is evaluated.
   ``gaMDAppliedScale`` then gives the weight to apply, on the CPU and on
   the GPU: training keeps it at 0.01 or above, production uses the raw
   value.
#. **Apply the correction once.** The unmodified total force already
   contains the dihedral force. The correction scales that total and adjusts
   the dihedral contribution by the difference required by the chain rule.
   The same weights apply to the corresponding force virials.
#. **Account for the sample.** In statistics stages the runtime updates the
   extrema for each sample and computes the mean and population standard
   deviation at the end of each window. Stage 4 uses the boosted total
   potential and the unboosted dihedral energy. Production parameters are
   fixed.

Dihedral forces and periodic boundaries
---------------------------------------

``c_gaMDDihedralInteractionTypes`` in ``gamdmath.h`` defines the dihedral
partition. The CPU reconstruction, GPU topology checks and GPU listed-force
dispatch must agree with this partition. ``gaMDDihedralEnergy`` sums the
corresponding energy terms.

The CPU helper calls the native bonded kernels with
``ForcesAndVirialAndEnergy`` to obtain the periodic shift forces needed for
the virial. The system energy already includes these interactions, so the
helper does not add their energy a second time. CPU and CUDA use the same
CMAP coefficients. At a periodic boundary, the grid point after the last
cell wraps to zero.

GPU scheduling and output
-------------------------

``mdrun/md.cpp`` decides whether the step needs host data. GPU coordinate
updates can still run when a potential term is available only on the host.
For example, with a dispersion or net-charge correction, the host evaluates
the weights from the complete potential and supplies them to the GPU.
These steps cannot defer energy processing or replay a CUDA Graph.

On eligible production steps the device reduces the energy terms, evaluates
the bias and stores the energy and force virial in the same history slot.
The constraint and update kernels record the matching constraint virial
and kinetic tensors. The host retains the corresponding box for each step.

Three conditions govern when these samples can be used:

* **Output ordering.** Coordinate and velocity copies wait for the update
  event after graph replay. A trajectory-only step does not drain the
  energy history.
* **History capacity.** The MD loop and the GPU executor both use
  ``GaMDGpuExecutor::sc_historyCapacity``. The host drains a full batch
  before another sample is appended, including during graph replay.
  ``EnergyOutput::completeDeferredGpuSamples`` combines matching energy,
  virial, kinetic and box histories in step order.
* **Coupling and checkpoints.** Thermostat sampling, center-of-mass removal,
  pressure coupling and checkpointing require current data independently
  of log and energy output intervals. A C-rescale step uses the corrected
  virial for that step.

The kinetic buffer reserves slot zero for the last half-step tensor of each
temperature group. Full-step tensors are averages of adjacent half steps.
When a batch is read back, the MD loop restores both tensors and the
corresponding reduction step. On restart, the saved half-step tensor is
needed if center-of-mass removal or box scaling changed the velocities
after sampling.

Checkpoint consistency
----------------------

Before the native checkpoint captures kinetic state and energy history,
the MD loop drains deferred samples, updates the GaMD text files and writes
the GaMD snapshot. The snapshot and checkpoint must describe compatible
steps.

A version 4 snapshot stores statistics **after** the saved sample and
``replay_bias`` **before** the update. Replaying that step uses the saved
force parameters and skips the statistics update. A new production segment
instead starts with the trained parameters. Preparation and production
snapshots use version 3.

The loader validates the active components, window state and trained bias
before choosing a snapshot or modifying text output. An exact checkpoint
match takes precedence. Stage exports preserve the backup paired with the
last native checkpoint. When switching from training to production at a
checkpoint, the runtime validates the new weights before replacing the
training records at that step.

The two text files answer different questions:

* ``gamd-reweight.dat`` records the bias applied to the coordinates at that
  MD step, in kcal/mol.
* ``gamd-para.dat`` records the parameters after the statistics update.
  Its energy columns use kJ/mol.

Diagnostics
-----------

A force override supplies diagnostic weights and biases without updating
training statistics. It uses immediate output so that a later batch cannot
repeat the same record. A force shadow compares a separate reconstruction
with the forces used for integration. Diagnostic buffers are independent
of the buffers used by the CPU correction.

Dihedral snapshots use zero-based topology atom indices on both CPU and
GPU. The GPU copies the dihedral forces only at the requested step and
uses that step's weights. The simulation logger reports the execution
mode and the results of requested comparisons.

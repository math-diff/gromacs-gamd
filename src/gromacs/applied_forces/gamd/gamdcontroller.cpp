/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 * \brief Advances GaMD stages, statistics and current-step bias accounting.
 *
 * \ingroup module_applied_forces
 */
#include "gmxpre.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <limits>

#include "gromacs/timing/wallcycle.h"
#include "gromacs/utility/exceptions.h"
#include "gromacs/utility/gmxassert.h"
#include "gromacs/utility/stringutil.h"

#include "gamddiagnostics.h"
#include "gamdruntime.h"

//! \cond internal
namespace gmx
{
namespace
{

//! Production reports a weight below this value once per boost. It does not limit the weight.
constexpr double c_productionScaleWarning = -0.01;

} // namespace

void GaMDRuntime::setCheckpointingThisStep(bool checkpointingThisStep)
{
    checkpointingThisStep_ = checkpointingThisStep;
}

GaMDStage GaMDParameters::stageAt(int64_t step) const
{
    if (restartMode != 0)
    {
        return GaMDStage::Production;
    }

    if (step <= conventionalPrepEnd)
    {
        return GaMDStage::ConventionalPreparation;
    }
    if (step <= conventionalEnd)
    {
        return GaMDStage::ConventionalStatistics;
    }
    if (step <= conventionalEnd + boostPrepLength)
    {
        return GaMDStage::BoostPreparation;
    }
    if (step <= conventionalEnd + boostLength)
    {
        return GaMDStage::BoostStatistics;
    }

    return GaMDStage::Production;
}

const GaMDStepPlan& GaMDRuntime::prepareStep(int64_t step, bool pressureCouplingThisStep, bool fromCheckpoint)
{
    if (stepPlan_.step == step)
    {
        return stepPlan_;
    }

    // 严格校验保证 igamd 为 1、2 或 3，之后各处都不再检查“未启用”。
    if (!parametersLoaded_)
    {
        loadParameters();
        loadRestartStateIfNeeded(step, fromCheckpoint);
    }

    // Current-step GaMD applies the final force correction later in do_force(),
    // after raw energies and raw listed forces for the current coordinates are available.
    stepResult_               = {};
    stepPlan_.step            = step;
    stepPlan_.bias.boostType  = parameters_.boostType;
    const GaMDStage stage     = parameters_.stageAt(step);
    if (stage == GaMDStage::Production && stepPlan_.bias.stage != GaMDStage::Production)
    {
        // 从训练或快照首次进入生产时，所有启用的偏置都必须已得到有效力常数。
        if (!diagnostics_.forceOverrides().enabled
            && ((gaMDUsesPotentialBoost(parameters_.boostType) && potentialStatistics_.forceConstant <= 0)
                || (gaMDUsesDihedralBoost(parameters_.boostType) && dihedralStatistics_.forceConstant <= 0)))
        {
            GMX_THROW(InconsistentInputError(
                    "GaMD production requires a positive trained force constant for each enabled "
                    "boost. Check the restart and the energy variation in the training windows."));
        }
        // 训练和生产的权重提醒含义不同，训练时提醒过，生产时仍要再提醒。
        warnedPotentialScale_ = false;
        warnedDihedralScale_  = false;
    }
    stepPlan_.bias.stage = stage;
    // 同一步续跑要用当初求力的参数；下一步再用已经更新好的统计量。
    if (step != replayStep_)
    {
        stepPlan_.bias.thresholdP = potentialStatistics_.threshold;
        stepPlan_.bias.kP         = potentialStatistics_.forceConstant;
        stepPlan_.bias.thresholdD = dihedralStatistics_.threshold;
        stepPlan_.bias.kD         = dihedralStatistics_.forceConstant;
    }

    // 只有 resident 路径会查询这个结果，而它总是缓冲生产文本输出，所以输出节奏本身不要求暂存。
    const bool forcedScale          = diagnostics_.forceOverrides().enabled;
    const bool writesDihedralForces = diagnostics_.dihedralForceOutputRequested(step);
    stepPlan_.requiresHostEnergy = stepPlan_.bias.stage != GaMDStage::Production || checkpointingThisStep_
                                   || pressureCouplingThisStep || forcedScale || writesDihedralForces;
    return stepPlan_;
}

GaMDBiasParameters GaMDRuntime::biasParameters() const
{
    return stepPlan_.bias;
}

bool GaMDRuntime::requiresHostEnergyThisStep(int64_t step) const
{
    GMX_RELEASE_ASSERT(stepPlan_.step == step, "GaMD host-staging query must use the prepared step");
    return stepPlan_.requiresHostEnergy;
}

bool GaMDRuntime::bufferedProductionOutputEnabled() const
{
    // 强制诊断已经即时写出当前步，不能再由缓冲输出重复写一遍。
    return bufferedProductionOutputEnabled_ && !diagnostics_.forceOverrides().enabled;
}

void GaMDRuntime::setBufferedProductionOutputEnabled(bool enabled)
{
    bufferedProductionOutputEnabled_ = enabled;
}

void GaMDRuntime::warnIfRunTooShort(int64_t initStep, int64_t nsteps)
{
    if (!parametersLoaded_ || nsteps < 0 || parameters_.restartMode != 0)
    {
        return;
    }

    // 阶段长度已在输入时检查；模拟总步数也要在相加之前排除溢出。
    if (initStep > std::numeric_limits<int64_t>::max() - nsteps)
    {
        GMX_THROW(InconsistentInputError(
                "GaMD init_step + nsteps exceeds the signed 64-bit step range."));
    }
    const int64_t adaptivePhaseEnd = parameters_.conventionalEnd + parameters_.boostLength;
    const int64_t plannedFinalStep = initStep + nsteps;
    if (adaptivePhaseEnd >= plannedFinalStep)
    {
        GMX_LOG(diagnostics_.logger().warning)
                .asParagraph()
                .appendTextFormatted("\n[GaMD WARNING] ntcmd + nteb = %" PRId64
                                     " >= planned final step = %" PRId64
                                     ".\n"
                                     "GaMD requires ntcmd + nteb < init_step + nsteps to reach the "
                                     "production stage.\n"
                                     "Increase nsteps or reduce ntcmd/nteb if production sampling "
                                     "is intended.\n\n",
                                     adaptivePhaseEnd,
                                     plannedFinalStep);
    }
}

double GaMDRuntime::checkedAppliedScale(const char* label,
                                        double      rawScale,
                                        double      energy,
                                        double      threshold,
                                        double      forceConstant,
                                        int64_t     step,
                                        bool*       warned)
{
    if (!std::isfinite(rawScale) || !std::isfinite(energy) || !std::isfinite(threshold)
        || !std::isfinite(forceConstant))
    {
        GMX_THROW(SimulationInstabilityError(
                formatString("Non-finite GaMD %s boost quantity at step %" PRId64
                             ": raw_scale=%g energy=%g "
                             "threshold_E=%g k=%g.",
                             label,
                             step,
                             rawScale,
                             energy,
                             threshold,
                             forceConstant)));
    }

    // 生产阶段直接用原始权重。能量到达训练最低值时权重本来就可以是零，明显更低时才提醒。
    const GaMDStage stage        = stepPlan_.bias.stage;
    const bool      inProduction = stage == GaMDStage::Production;
    const double    warningLimit = inProduction ? c_productionScaleWarning : c_gaMDScaleFloor;
    if (rawScale < warningLimit && !*warned)
    {
        const char* explanation =
                inProduction
                        ? "The energy is below E - 1/k, where this weight is zero. Production "
                          "applies the weight without a limit, and the recorded boost matches "
                          "the force. If gamd-reweight.dat often shows negative weights, repeat "
                          "the training with more sampling. Further occurrences are not reported."
                        : "The applied weight is held at 0.01, and the boost energy follows the "
                          "tangent at this limit.";
        GMX_LOG(diagnostics_.logger().warning)
                .asParagraph()
                .appendTextFormatted(
                        "\n[GaMD WARNING] %s raw force weight is below %g at step %" PRId64
                        ": raw_weight=%.17g, energy=%.17g kJ/mol, E=%.17g kJ/mol, "
                        "k=%.17g (kJ/mol)^-1. %s\n\n",
                        label,
                        warningLimit,
                        step,
                        rawScale,
                        energy,
                        threshold,
                        forceConstant,
                        explanation);
        *warned = true;
    }
    return gaMDAppliedScale(stage, rawScale);
}

GaMDStepResult GaMDRuntime::evaluateAppliedBias(int64_t step, double potentialEnergy, double dihedralEnergy)
{
    // 重放快照时，告警必须使用求力的步首参数，而不是步末统计。
    const auto&    bias   = stepPlan_.bias;
    GaMDStepResult result = evaluateGaMDBias(bias, potentialEnergy, dihedralEnergy);
    if (stepPlan_.bias.stage < GaMDStage::BoostPreparation)
    {
        return result;
    }

    // 双重偏置时总势能偏置作用在加上二面角偏置后的能量上，权重提醒也报告这个能量。
    double totalEnergyForPotentialBoost = potentialEnergy;
    if (parameters_.boostType == 3)
    {
        totalEnergyForPotentialBoost += result.boostD;
    }
    if (!std::isfinite(result.boostP) || !std::isfinite(result.boostD))
    {
        GMX_THROW(SimulationInstabilityError(formatString(
                "Non-finite GaMD boost energy at step %" PRId64 ": boostP=%g boostD=%g.",
                step,
                result.boostP,
                result.boostD)));
    }
    result.scaleP = checkedAppliedScale("total-potential",
                                        result.scaleP,
                                        totalEnergyForPotentialBoost,
                                        bias.thresholdP,
                                        bias.kP,
                                        step,
                                        &warnedPotentialScale_);
    result.scaleD = checkedAppliedScale(
            "dihedral", result.scaleD, dihedralEnergy, bias.thresholdD, bias.kD, step, &warnedDihedralScale_);
    return result;
}

void GaMDRuntime::finalizeCurrentStep(int64_t        step,
                                      double         totalPotentialEnergy,
                                      double         dihedralEnergy,
                                      gmx_wallcycle* wallCycle)
{
    if (lastAccountedStep_ == step)
    {
        return;
    }
    wallcycle_start(wallCycle, WallCycleCounter::GaMDFinalize);
    lastAccountedStep_ = step;

    GMX_RELEASE_ASSERT(stepPlan_.step == step, "GaMD finalization must use the prepared step");
    stepResult_.potentialEnergy = totalPotentialEnergy;
    stepResult_.dihedralEnergy  = dihedralEnergy;

    const GaMDForceOverrides& forceOverrides = diagnostics_.forceOverrides();
    if (forceOverrides.enabled)
    {
        // 强制诊断直接采用配置的力权重和偏置能量，不更新统计量，也不提醒低权重。
        stepResult_.scaleP = gaMDAppliedScale(stepPlan_.bias.stage, forceOverrides.totalScale);
        stepResult_.scaleD = gaMDAppliedScale(stepPlan_.bias.stage, forceOverrides.dihedralScale);
        stepResult_.boostP = forceOverrides.potentialBoost;
        stepResult_.boostD = forceOverrides.dihedralBoost;
    }
    else
    {
        stepResult_ = evaluateAppliedBias(step, totalPotentialEnergy, dihedralEnergy);

        if (gaMDUpdatesStatistics(stepPlan_.bias.stage) && step != replayStep_)
        {
            const bool updateAverageWindow    = (step % parameters_.averagingWindow == 0);
            double     totalPotentialForStats = totalPotentialEnergy;
            if (stepPlan_.bias.stage == GaMDStage::BoostStatistics)
            {
                // 保留原来的相加顺序，避免改变统计量的浮点舍入结果。
                totalPotentialForStats = totalPotentialEnergy + stepResult_.boostP + stepResult_.boostD;
            }

            if (gaMDUsesPotentialBoost(parameters_.boostType))
            {
                updateGaMDStatistics(totalPotentialForStats,
                                     compat::make_not_null(&potentialStatistics_),
                                     compat::make_not_null(&potentialWindowStatistics_));
                if (updateAverageWindow)
                {
                    finalizeWindowStatistics(compat::make_not_null(&potentialWindowStatistics_),
                                             compat::make_not_null(&potentialStatistics_));
                }
            }

            if (gaMDUsesDihedralBoost(parameters_.boostType))
            {
                updateGaMDStatistics(dihedralEnergy,
                                     compat::make_not_null(&dihedralStatistics_),
                                     compat::make_not_null(&dihedralWindowStatistics_));
                if (updateAverageWindow)
                {
                    finalizeWindowStatistics(compat::make_not_null(&dihedralWindowStatistics_),
                                             compat::make_not_null(&dihedralStatistics_));
                }
            }

            const bool updateBiasParameters = (stepPlan_.bias.stage == GaMDStage::ConventionalStatistics
                                               && step == parameters_.conventionalEnd)
                                              || stepPlan_.bias.stage == GaMDStage::BoostStatistics;
            if (updateBiasParameters)
            {
                if (gaMDUsesPotentialBoost(parameters_.boostType))
                {
                    calculateThresholdAndForceConstant(parameters_.potentialMode,
                                                       parameters_.potentialSigmaLimit,
                                                       compat::make_not_null(&potentialStatistics_));
                }
                if (gaMDUsesDihedralBoost(parameters_.boostType))
                {
                    calculateThresholdAndForceConstant(parameters_.dihedralMode,
                                                       parameters_.dihedralSigmaLimit,
                                                       compat::make_not_null(&dihedralStatistics_));
                }
            }
        }
    }

    wallcycle_stop(wallCycle, WallCycleCounter::GaMDFinalize);
    wallcycle_start(wallCycle, WallCycleCounter::GaMDOutput);
    if (replaceTrainingRows_)
    {
        // 只保留前一步及更早的记录；本步由原来的输出流程按生产参数写一次。
        reconcileTextOutput(step - 1, step);
        replaceTrainingRows_ = false;
    }
    // 强制诊断已关闭缓冲输出，所以每一步都在这里即时写出。
    if (!bufferedProductionOutputEnabled() || stepPlan_.bias.stage != GaMDStage::Production)
    {
        writeParameterLine(step, true);
        writeReweightRecord(step, stepResult_, true);
    }
    wallcycle_stop(wallCycle, WallCycleCounter::GaMDOutput);
}

void GaMDRuntime::writeBufferedProductionOutput(ArrayRef<const int64_t> deferredSteps,
                                                ArrayRef<const std::array<real, F_NRE>> deferredEnergySamples,
                                                int64_t        currentStep,
                                                gmx_wallcycle* wallCycle)
{
    if (!bufferedProductionOutputEnabled())
    {
        return;
    }
    GMX_RELEASE_ASSERT(deferredSteps.size() == deferredEnergySamples.size(),
                       "Buffered GaMD output steps and energy samples must match");
    if (stepPlan_.bias.stage != GaMDStage::Production)
    {
        GMX_RELEASE_ASSERT(deferredSteps.empty(),
                           "Buffered GaMD output may defer samples only in production stage 5");
        return;
    }

    wallcycle_start(wallCycle, WallCycleCounter::GaMDOutput);
    for (Index sampleIndex = 0; sampleIndex < deferredEnergySamples.ssize(); ++sampleIndex)
    {
        const auto& sample          = deferredEnergySamples[sampleIndex];
        float       potentialEnergy = 0;
        for (int interactionType = 0; interactionType < F_EPOT; ++interactionType)
        {
            if (interactionType != F_DISRESVIOL && interactionType != F_ORIRESDEV)
            {
                potentialEnergy += sample[interactionType];
            }
        }
        const float dihedralEnergy = gaMDDihedralEnergy(sample.data());

        const GaMDStepResult record =
                evaluateAppliedBias(deferredSteps[sampleIndex], potentialEnergy, dihedralEnergy);
        writeParameterLine(deferredSteps[sampleIndex], false);
        writeReweightRecord(deferredSteps[sampleIndex], record, false);
    }

    writeParameterLine(currentStep, false);
    writeReweightRecord(currentStep, stepResult_, false);
    if ((parameterFile_ != nullptr
         && (std::fflush(parameterFile_.get()) != 0 || std::ferror(parameterFile_.get()) != 0))
        || (reweightFile_ != nullptr
            && (std::fflush(reweightFile_.get()) != 0 || std::ferror(reweightFile_.get()) != 0)))
    {
        GMX_THROW(FileIOError(formatString(
                "Failed to flush buffered GaMD output at step %" PRId64 ".", currentStep)));
    }
    wallcycle_stop(wallCycle, WallCycleCounter::GaMDOutput);
}

} // namespace gmx
//! \endcond

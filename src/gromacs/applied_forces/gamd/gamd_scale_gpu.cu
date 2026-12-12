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
 * \brief CUDA evaluation of the shared GaMD bias and diagnostic force overrides.
 *
 * \ingroup module_applied_forces
 */

#include "gmxpre.h"

#include "gamd_scale_gpu.h"

#include "gromacs/gpu_utils/cudautils.cuh"

#include "gamdmath.h"

//! \cond internal
namespace gmx
{

namespace
{

/*! \internal \brief Returns the device energy that stands for one host F_* energy term.
 *
 * The short-range nonbonded and reciprocal terms come from their producers'
 * buffers, all other terms from the listed-force energies, so that device sums
 * follow the order of the host sum_epot().
 */
__device__ __forceinline__ float gamdDeviceEnergyTerm(const int    fType,
                                                      const float* gm_nbLJEnergy,
                                                      const float* gm_nbElecEnergy,
                                                      const float* gm_pmeEnergy,
                                                      const float* gm_listedEnergies)
{
    if (fType == F_COUL_SR)
    {
        return gm_nbElecEnergy[0];
    }
    if (fType == F_LJ)
    {
        return gm_nbLJEnergy[0];
    }
    if (fType == F_COUL_RECIP)
    {
        return gm_pmeEnergy[0];
    }
    return gm_listedEnergies[fType];
}

/*! \internal \brief Evaluate one ordered sample and store its energy and virial together. */
__global__ void gamdProductionScaleKernel(const GaMDBiasBuffers    buffers,
                                          const GaMDBiasParameters parameters,
                                          const GaMDForceOverrides forceOverrides)
{
    // 图重放时也由设备分配槽位。越界时保留计数，回传时由现有容量检查报错。
    int    sampleIndex = -1;
    float* sample      = nullptr;
    if (buffers.historyStatus != nullptr)
    {
        sampleIndex = atomicAdd(&buffers.historyStatus->count, 1);
        if (sampleIndex < buffers.historyCapacity)
        {
            sample = buffers.energyHistory + sampleIndex * F_NRE;
        }
    }

    // 按 sum_epot 的次序单精度求和，同一遍循环填好历史，避免重复读取。
    float potential = 0;
    for (int interactionType = 0; interactionType < F_EPOT; ++interactionType)
    {
        const float term = gamdDeviceEnergyTerm(
                interactionType, buffers.lennardJones, buffers.electrostatic, buffers.reciprocal, buffers.listed);
        if (interactionType != F_DISRESVIOL && interactionType != F_ORIRESDEV)
        {
            potential += term;
        }
        if (sample != nullptr)
        {
            sample[interactionType] = term;
        }
    }
    float* gm_gamdState                 = buffers.state;
    gm_gamdState[c_gaMDPotentialEnergy] = potential;
    gm_gamdState[c_gaMDDihedralEnergy]  = gaMDDihedralEnergy(buffers.listed);
    GaMDStepResult result;
    if (forceOverrides.enabled)
    {
        // CPU 和 CUDA 共用诊断配置，让力、维里和输出都读取同一份结果。
        result.scaleP = forceOverrides.totalScale;
        result.scaleD = forceOverrides.dihedralScale;
        result.boostP = forceOverrides.potentialBoost;
        result.boostD = forceOverrides.dihedralBoost;
    }
    else
    {
        // 普通 GaMD 继续使用共享公式，保持原有计算顺序。
        result = evaluateGaMDBias(
                parameters, gm_gamdState[c_gaMDPotentialEnergy], gm_gamdState[c_gaMDDihedralEnergy]);
    }

    // 延后步仅在生产阶段使用。第一处越界要跨图重放保留到主机检查，后续步不能覆盖。
    if (sample != nullptr)
    {
        auto& unsafe = buffers.historyStatus->firstUnsafeSample;
        if (unsafe == 0 && (result.scaleP < c_gaMDScaleFloor || result.scaleD < c_gaMDScaleFloor))
        {
            unsafe = sampleIndex + 1;
        }
        if (unsafe != 0)
        {
            // 已排队的图不能撤回。停止施加偏置，不再记录样本；主机在输出前拒绝整批。
            gm_gamdState[c_gaMDPotentialScale] = 1.0F;
            gm_gamdState[c_gaMDDihedralScale]  = 1.0F;
            return;
        }
    }
    gm_gamdState[c_gaMDPotentialScale] = static_cast<float>(fmax(c_gaMDScaleFloor, result.scaleP));
    gm_gamdState[c_gaMDDihedralScale]  = static_cast<float>(fmax(c_gaMDScaleFloor, result.scaleD));
    gm_gamdState[c_gaMDPotentialBoost] = static_cast<float>(result.boostP);
    gm_gamdState[c_gaMDDihedralBoost]  = static_cast<float>(result.boostD);

    if (sample != nullptr)
    {
        sample[F_EPOT] =
                potential + gm_gamdState[c_gaMDPotentialBoost] + gm_gamdState[c_gaMDDihedralBoost];
        for (int term = F_EPOT + 1; term < F_NRE; ++term)
        {
            sample[term] = 0;
        }

        // 力维里必须与能量共用同一个槽位和同一组单精度权重。
        const float scaleP     = gm_gamdState[c_gaMDPotentialScale];
        const float correction = scaleP * (gm_gamdState[c_gaMDDihedralScale] - 1.0F);
        float*      virial     = buffers.forceVirialHistory + sampleIndex * DIM * DIM;
        for (int component = 0; component < DIM * DIM; ++component)
        {
            float value =
                    scaleP * (buffers.shortRangeVirial[component] + buffers.reciprocal[1 + component]);
            if (correction != 0.0F)
            {
                value += correction * buffers.dihedralVirial[component];
            }
            virial[component] = value;
        }
    }
}

} // namespace

void launchGamdProductionScaleKernel(const GaMDBiasBuffers&    buffers,
                                     const GaMDBiasParameters& parameters,
                                     const GaMDForceOverrides& forceOverrides,
                                     const DeviceStream&       deviceStream)
{
    // 默认启动配置就是单线程：1 个块、1 个线程、无共享内存。
    KernelLaunchConfig config;
    auto               kernel = gamdProductionScaleKernel;
    const auto         kernelArgs =
            prepareGpuKernelArguments(kernel, config, &buffers, &parameters, &forceOverrides);
    launchGpuKernel(kernel, config, deviceStream, nullptr, "Evaluate GaMD production scale", kernelArgs);
}

} // namespace gmx
//! \endcond

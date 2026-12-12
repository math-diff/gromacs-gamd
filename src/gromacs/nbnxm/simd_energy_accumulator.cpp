/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2023- The GROMACS Authors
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

/*! \internal
 * \ingroup __module_nbnxm
 *
 * \brief Implements classes for accumulating Coulomb and VdW energy contributions
 *
 * \author Berk Hess <hess@kth.se>
 */

#include "simd_energy_accumulator.h"

#include "config.h"

#include <algorithm>

#include "gromacs/math/functions.h"
#include "gromacs/utility/gmxassert.h"

namespace gmx
{

namespace
{

//! Returns the smallest p such with 2^p >= n
int log2LargerEq(const int n)
{
    int log2 = 0;
    while (n > (1 << log2))
    {
        log2++;
    }

    return log2;
}

} // namespace

EnergyGroupsPerCluster::EnergyGroupsPerCluster(const int numEnergyGroups, const int iClusterSize) :
    numEnergyGroups2Log_(log2LargerEq(numEnergyGroups)),
    mask_((1 << numEnergyGroups2Log_) - 1),
    iClusterSize_(iClusterSize)
{
}

void EnergyGroupsPerCluster::setEnergyGroups(ArrayRef<const int> energyGroups)
{
    GMX_ASSERT(energyGroups.ssize() % iClusterSize_ == 0,
               "The number of indices should be a multiple of the i-cluster size");
    const int numIClusters = energyGroups.ssize() / iClusterSize_;

    energyGroups_.resize(numIClusters);

    for (int iCluster = 0; iCluster < numIClusters; iCluster++)
    {
        // Store all energy group indices for an i-cluster in one int
        int comb = 0;
        for (int i = 0; i < iClusterSize_; i++)
        {
            comb |= energyGroups[iCluster * iClusterSize_ + i] << (i * numEnergyGroups2Log_);
        }
        energyGroups_[iCluster] = comb;
    }
}

void EnergyAccumulator<false, true>::getEnergies(ArrayRef<real> coulombEnergies,
                                                 ArrayRef<real> vdwEnergies) const
{
    GMX_ASSERT(gmx::ssize(coulombEnergies) == 1, "Buffer should have size 1");
    GMX_ASSERT(gmx::ssize(vdwEnergies) == 1, "Buffer should have size 1");

    coulombEnergies[0] = static_cast<real>(coulombEnergyReal_);
    vdwEnergies[0]     = static_cast<real>(vdwEnergyReal_);
}

EnergyAccumulator<true, true>::EnergyAccumulator(const int numEnergyGroups,
                                                 const int iClusterSize,
                                                 const int jClusterSize) :
    numGroups_(numEnergyGroups),
    numGroups2Log_(log2LargerEq(numEnergyGroups)),
    iShift_(log2LargerEq(numEnergyGroups)),
    iMask_((1 << iShift_) - 1),
    jShift_(log2LargerEq(numEnergyGroups) * 2),
#if GMX_SIMD
    jMask_((1 << jShift_) - 1),
#endif
    jStride_(jClusterSize),
    iStride_(numEnergyGroups * (1 << numGroups2Log_) * jStride_),
    energyGroups_(nullptr)
{
    // 同一对组只需容纳一个 j 簇，不再为每对原子重复分配整个簇。
    const int numBinsUsed = numGroups_ * iStride_;
    coulombEnergyGroupPairBins_.resize(numBinsUsed);
    vdwEnergyGroupPairBins_.resize(numBinsUsed);

    coulombBinIAtomPtrs_.resize(iClusterSize);
    vdwBinIAtomPtrs_.resize(iClusterSize);
}

void EnergyAccumulator<true, true>::clearEnergiesAndSetEnergyGroupsForJClusters(
        const EnergyGroupsPerCluster& energyGroupsPerCluster)
{
    std::fill(vdwEnergyGroupPairBins_.begin(), vdwEnergyGroupPairBins_.end(), 0.0_real);
    std::fill(coulombEnergyGroupPairBins_.begin(), coulombEnergyGroupPairBins_.end(), 0.0_real);

    energyGroups_ = energyGroupsPerCluster.energyGroups_.data();
}

void EnergyAccumulator<true, true>::getEnergies(ArrayRef<real> coulombEnergies, ArrayRef<real> vdwEnergies) const
{
    GMX_ASSERT(coulombEnergies.ssize() == numGroups_ * numGroups_,
               "Buffer should have size #energy-groups^2");
    GMX_ASSERT(vdwEnergies.ssize() == coulombEnergies.ssize(),
               "Energy buffers should have equal size");

    // 桶的低位和高位分别标识相邻两个 j 原子的组。把目标组在这两个位置的贡献都收齐。
    const int storage = 1 << numGroups2Log_;
    for (int row = 0; row < numGroups_; ++row)
    {
        for (int group = 0; group < numGroups_; ++group)
        {
            double coulomb = 0;
            double vdw     = 0;
            for (int partner = 0; partner < numGroups_; ++partner)
            {
                const int first  = row * iStride_ + (partner * storage + group) * jStride_;
                const int second = row * iStride_ + (group * storage + partner) * jStride_ + 1;
                for (int lane = 0; lane < jStride_; lane += 2)
                {
                    coulomb += coulombEnergyGroupPairBins_[first + lane]
                               + coulombEnergyGroupPairBins_[second + lane];
                    vdw += vdwEnergyGroupPairBins_[first + lane] + vdwEnergyGroupPairBins_[second + lane];
                }
            }
            coulombEnergies[row * numGroups_ + group] = static_cast<real>(coulomb);
            vdwEnergies[row * numGroups_ + group]     = static_cast<real>(vdw);
        }
    }
}

} // namespace gmx

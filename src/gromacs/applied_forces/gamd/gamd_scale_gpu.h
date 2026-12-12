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
 * \brief Declares CUDA launch support for the device bias state.
 *
 * \ingroup module_applied_forces
 */
#ifndef GMX_APPLIED_FORCES_GAMD_GAMD_SCALE_GPU_H
#define GMX_APPLIED_FORCES_GAMD_GAMD_SCALE_GPU_H

#include "gromacs/gpu_utils/devicebuffer.h"
#include "gromacs/gpu_utils/gputraits.h"

namespace gmx
{

//! \cond internal
//! \addtogroup module_applied_forces
//! \{

struct GaMDBiasParameters;
struct GaMDForceOverrides;
struct GaMDHistoryStatus;

/*! \brief Device inputs and outputs for one scalar bias evaluation. */
struct GaMDBiasBuffers
{
    const float* lennardJones;       //!< Short-range Lennard-Jones energy.
    const float* electrostatic;      //!< Short-range electrostatic energy.
    const float* reciprocal;         //!< PME energy followed by its virial.
    const float* listed;             //!< Listed terms indexed by interaction type.
    float*       state;              //!< Energies, force weights and boosts.
    const float* shortRangeVirial;   //!< Short-range force virial.
    const float* dihedralVirial;     //!< Dihedral virial before correction.
    GaMDHistoryStatus* historyStatus;      //!< Null on steps without a deferred record.
    int          historyCapacity;    //!< Maximum number of records.
    float*       energyHistory;      //!< Per-step interaction energies.
    float*       forceVirialHistory; //!< Corrected force virials in the same order.
};

//! Reduce energies, evaluate the bias and optionally save the paired history sample.
void launchGamdProductionScaleKernel(const GaMDBiasBuffers&    buffers,
                                     const GaMDBiasParameters& parameters,
                                     const GaMDForceOverrides& forceOverrides,
                                     const DeviceStream&       deviceStream);

//! \}
//! \endcond

} // namespace gmx

#endif // GMX_APPLIED_FORCES_GAMD_GAMD_SCALE_GPU_H

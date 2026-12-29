/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026 The GROMACS Authors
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
 * \brief
 * Tests for GaMD behavior.
 *
 * \ingroup module_applied_forces
 */
#include "gmxpre.h"

#include "config.h"

#include <csignal>
#include <cstdlib>

#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#if defined(__linux__)
#    include <sys/resource.h>
#endif

#include "gromacs/applied_forces/gamd/gamddiagnostics.h"
#include "gromacs/applied_forces/gamd/gamddihedralforces.h"
#include "gromacs/applied_forces/gamd/gamdexecution.h"
#include "gromacs/applied_forces/gamd/gamdmdmodule.h"
#include "gromacs/applied_forces/gamd/gamdruntime.h"
#include "gromacs/mdrunutility/mdmodulesnotifiers.h"
#include "gromacs/mdtypes/forcerec.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/utility/exceptions.h"
#include "gromacs/utility/gmxassert.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/utility/textreader.h"

#include "testutils/loggertest.h"
#include "testutils/setenv.h"
#include "testutils/testasserts.h"
#include "testutils/testfilemanager.h"

namespace gmx
{
namespace test
{
namespace
{

class ScopedWorkingDirectory
{
public:
    explicit ScopedWorkingDirectory(const std::filesystem::path& path) :
        originalPath_(std::filesystem::current_path()), path_(path)
    {
        std::filesystem::create_directories(path_);
        std::filesystem::current_path(path_);
    }

    ~ScopedWorkingDirectory()
    {
        std::error_code errorCode;
        std::filesystem::current_path(originalPath_, errorCode);
        std::filesystem::remove_all(path_, errorCode);
    }

private:
    std::filesystem::path originalPath_;
    std::filesystem::path path_;
};

//! 选择器的运行时开关；默认值是受支持的 GPU-resident 组合。
struct GaMDRuntimeChoices
{
    bool useGpuNonbonded           = true;
    bool useGpuPme                 = true;
    bool useGpuBonded              = true;
    bool useGpuUpdate              = true;
    bool havePpDomainDecomposition = false;
    bool haveDDAtomOrdering        = false;
    bool haveSeparatePmeRank       = false;
    bool useReplicaExchange        = false;
    bool doRerun                   = false;
};

//! 用具名开关调用选择器，测试里不必数布尔参数的位置。
GaMDExecutionMode selectExecutionMode(const t_inputrec& inputrec, const GaMDRuntimeChoices& choices)
{
    return selectGaMDExecutionMode(inputrec,
                                   choices.useGpuNonbonded,
                                   choices.useGpuPme,
                                   choices.useGpuBonded,
                                   choices.useGpuUpdate,
                                   choices.havePpDomainDecomposition,
                                   choices.haveDDAtomOrdering,
                                   choices.haveSeparatePmeRank,
                                   choices.useReplicaExchange,
                                   choices.doRerun);
}

//! 打开 GaMD，并满足两条路径共同的输入要求：md 积分器（默认值）且每步计算能量。
void setSupportedGaMDInput(t_inputrec* inputrec)
{
    inputrec->bDoGaMD       = true;
    inputrec->nstcalcenergy = 1;
}

//! 设置温度耦合组数；done_inputrec 会逐组释放退火数组，所以要一起分配。
void setTemperatureCouplingGroupCount(t_inputrec* inputrec, int numGroups)
{
    inputrec->opts.ngtc = numGroups;
    snew(inputrec->opts.anneal_time, numGroups);
    snew(inputrec->opts.anneal_temp, numGroups);
}

std::vector<std::vector<double>> readNumericRows(const std::filesystem::path& path)
{
    std::ifstream                    input(path);
    std::string                      line;
    std::vector<std::vector<double>> rows;

    while (std::getline(input, line))
    {
        std::istringstream lineStream(line);
        std::string        firstToken;
        if (!(lineStream >> firstToken) || firstToken[0] == '#')
        {
            continue;
        }

        std::vector<double> row;
        row.push_back(std::stod(firstToken));

        double value = 0.0;
        while (lineStream >> value)
        {
            row.push_back(value);
        }

        rows.push_back(std::move(row));
    }

    return rows;
}

std::vector<double> readLastNumericColumns(const std::filesystem::path& path)
{
    const auto rows = readNumericRows(path);
    if (rows.empty())
    {
        return {};
    }

    return rows.back();
}

Index countNumericRows(const std::filesystem::path& path)
{
    return ssize(readNumericRows(path));
}

class GaMDTest : public ::testing::Test
{
protected:
    std::unique_ptr<GaMDMDModule> gaMDModule_ = std::make_unique<GaMDMDModule>();
};

std::string productionRestartWithInterval(int interval)
{
    return "version 3\nsaved_step 10\nproduction_restart 1\n"
           "params 1 1 1 1 10 20 10 20 10 " + std::to_string(interval) + " 25.104 25.104\n"
           "windowP 0 0 0\nwindowD 0 0 0\n"
           "statP 10 0 5 2 0 2 10 1 0.1\n"
           "statD -1e99 1e99 0 0.001 0 0 0 0 0\n";
}

const std::string c_validGaMDRestart = productionRestartWithInterval(50);

void writeGaMDProductionInput(const std::string& restartContents)
{
    std::ofstream input("gamd.in");
    input << "igamd 1\nirest_gamd 1\niE 1\niEP 1\nreweight_nst 50\nsigma0P 6.0\n";
    std::ofstream restart("gamd-restart.dat");
    restart << restartContents;
}

TEST(GaMDExecutionTest, NetChargeIgnoresRoundoffButChecksBothTopologies)
{
    t_forcerec forceRecord;
    // 中性体系不应因为读入电荷的舍入误差，退回逐步主机权重计算。
    forceRecord.qsum = { 1e-4, -1e-4 };
    EXPECT_FALSE(forceRecord.hasNetCharge());
    forceRecord.qsum = { -1.0, 0.0 };
    EXPECT_TRUE(forceRecord.hasNetCharge());
    forceRecord.qsum = { 0.0, 1.0 };
    EXPECT_TRUE(forceRecord.hasNetCharge());
}

TEST(GaMDParameterTest, LegacyInputCommentsUseNativeTokenization)
{
    const std::vector<std::string> expected{ "ntcmd", "200" };
    EXPECT_EQ(splitGaMDInputLine("ntcmd 200#comment"), expected);
    EXPECT_EQ(splitGaMDInputLine("  ntcmd 200 ; comment\r\n"), expected);
    EXPECT_TRUE(splitGaMDInputLine("; comment only").empty());
    EXPECT_TRUE(splitGaMDInputLine("  # comment only").empty());
}

TEST(GaMDModuleOwnershipTest, LoggerComesFromSimulationSetup)
{
    LoggerTestHelper log;
    log.expectEntryMatchingRegex(MDLogger::LogLevel::Info, "GaMD GPU energy shadow");
    GaMDMDModule       module;
    MDModulesNotifiers notifiers;
    module.subscribeToSimulationSetupNotifications(&notifiers);
    notifiers.simulationSetupNotifier_.notify(log.logger());
    validateGaMDGpuShadowEnergy(module.diagnostics().logger(), 1, GaMDStepResult{}, GaMDStepResult{});
}

TEST(GaMDModuleOwnershipTest, LoggerFollowsReopenedLogFile)
{
    // 追加续跑时，mdrun 先通知模块，再把同一个日志对象改接到重新打开的日志文件。
    LoggerTestHelper reopenedLog;
    reopenedLog.expectEntryMatchingRegex(MDLogger::LogLevel::Info, "GaMD GPU energy shadow");
    GaMDMDModule       module;
    MDModulesNotifiers notifiers;
    MDLogger           mdlog;
    module.subscribeToSimulationSetupNotifications(&notifiers);
    notifiers.simulationSetupNotifier_.notify(mdlog);
    mdlog = reopenedLog.logger();
    validateGaMDGpuShadowEnergy(module.diagnostics().logger(), 1, GaMDStepResult{}, GaMDStepResult{});
}

TEST_F(GaMDTest, NativeReaderPreservesAttachedRestartComments)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    std::string            restart = c_validGaMDRestart;
    restart.replace(restart.find("version 3\n"),
                    std::string("version 3\n").size(),
                    "version 3#version comment\r\n");
    restart.replace(restart.find("saved_step 10\n"),
                    std::string("saved_step 10\n").size(),
                    "saved_step 10;saved-step comment\n");
    writeGaMDProductionInput(restart);
    {
        std::ofstream input("gamd.in", std::ios::app);
        input << "debug 0#input comment\n";
    }
    const GaMDStepPlan& plan = gaMDModule_->prepareStep(0);
    EXPECT_EQ(plan.bias.stage, GaMDStage::Production);
    EXPECT_DOUBLE_EQ(plan.bias.thresholdP, 10.0);
}

TEST_F(GaMDTest, RuntimeInputErrorsUseProjectExceptions)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    {
        std::ofstream input("gamd.in");
        input << "igamd invalid\n";
    }
    GaMDDiagnostics diagnostics;
    GaMDRuntime     runtime(diagnostics);
    EXPECT_THROW_GMX(runtime.prepareStep(0, false), InvalidInputError);
}

TEST(GaMDDiagnosticsTest, RequestedOutputOpenErrorsAreReported)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory           workingDirectory(directory);
    const std::array<const char*, 2> fileVariables = { "GMX_GAMD_DIH_FORCE_DEBUG_FILE",
                                                       "GMX_GAMD_FORCE_DEBUG_FILE" };
    for (Index fileIndex = 0; fileIndex < ssize(fileVariables); ++fileIndex)
    {
        gmxSetenv(fileVariables[fileIndex], "missing-directory/diagnostic.dat", 1);
        EXPECT_THROW_GMX(GaMDDiagnostics(), FileIOError);
        gmxUnsetenv(fileVariables[fileIndex]);
    }
}

TEST(GaMDDiagnosticsTest, RequestedOutputWriteErrorsAreReported)
{
#if GMX_NATIVE_WINDOWS
    GTEST_SKIP() << "The /dev/full write-error check requires a POSIX device.";
#else
    if (!std::filesystem::exists("/dev/full"))
    {
        GTEST_SKIP() << "The /dev/full device is unavailable.";
    }
    const std::array<const char*, 2> fileVariables = { "GMX_GAMD_DIH_FORCE_DEBUG_FILE",
                                                       "GMX_GAMD_FORCE_DEBUG_FILE" };
    for (Index fileIndex = 0; fileIndex < ssize(fileVariables); ++fileIndex)
    {
        gmxSetenv(fileVariables[fileIndex], "/dev/full", 1);
        EXPECT_THROW_GMX(GaMDDiagnostics(), FileIOError);
        gmxUnsetenv(fileVariables[fileIndex]);
    }
#endif
}

TEST(GaMDDiagnosticsTest, DihedralSnapshotIsWeightedOrderedAndWrittenOnce)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_FILE", "dihedral.dat", 1);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_STEP", "7", 1);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_BEGIN", "1", 1);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_COUNT", "2147483647", 1);
    {
        GaMDDiagnostics           diagnostics;
        const std::array<RVec, 3> rawForces = { RVec(4, 0, 0), RVec(0, 8, 0), RVec(0, 0, 12) };
        const std::array<int, 3>  topologyIndices = { 2, 0, 1 };
        EXPECT_FALSE(diagnostics.dihedralForceOutputRequested(6));
        EXPECT_TRUE(diagnostics.dihedralForceOutputRequested(7));
        diagnostics.dumpDihedralForces(6, rawForces, 0.25, topologyIndices);
        EXPECT_TRUE(diagnostics.dihedralForceOutputRequested(7));
        diagnostics.dumpDihedralForces(7, rawForces, 0.25, topologyIndices);
        EXPECT_FALSE(diagnostics.dihedralForceOutputRequested(7));
        diagnostics.dumpDihedralForces(7, rawForces, 0.5, topologyIndices);
        diagnostics.finishDihedralStep(7);
        EXPECT_EQ(rawForces[0][XX], 4);
        EXPECT_EQ(rawForces[2][ZZ], 12);
    }
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_FILE");
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_STEP");
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_BEGIN");
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_COUNT");
    const auto rows = readNumericRows("dihedral.dat");
    ASSERT_EQ(rows.size(), 2U);
    ASSERT_EQ(rows[0].size(), 6U);
    ASSERT_EQ(rows[1].size(), 6U);
    EXPECT_EQ(rows[0][0], 7);
    EXPECT_EQ(rows[0][1], 1);
    EXPECT_EQ(rows[0][4], 3);
    EXPECT_EQ(rows[0][5], 3);
    EXPECT_EQ(rows[1][1], 2);
    EXPECT_EQ(rows[1][2], 1);
    EXPECT_EQ(rows[1][5], 1);
}

TEST(GaMDDiagnosticsTest, MissingRequestedDihedralSnapshotIsRejected)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_FILE", "dihedral.dat", 1);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_STEP", "7", 1);
    {
        GaMDDiagnostics diagnostics;
        EXPECT_THROW_GMX(diagnostics.finishDihedralStep(7), InternalError);
    }
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_FILE");
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_STEP");
}

TEST(GaMDDiagnosticsTest, DihedralOutputStagesOnlyTheRequestedStep)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    writeGaMDProductionInput(c_validGaMDRestart);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_FILE", "dihedral.dat", 1);
    gmxSetenv("GMX_GAMD_DIH_FORCE_DEBUG_STEP", "7", 1);
    {
        GaMDMDModule module;
        module.setBufferedProductionOutputEnabled(true);
        module.prepareStep(6);
        EXPECT_FALSE(module.requiresHostEnergyThisStep(6));
        module.prepareStep(7);
        EXPECT_TRUE(module.requiresHostEnergyThisStep(7));
        const std::array<RVec, 1> forces = { RVec(1, 2, 3) };
        module.diagnostics().dumpDihedralForces(7, forces, 1.0);
        module.prepareStep(8);
        EXPECT_FALSE(module.requiresHostEnergyThisStep(8));
    }
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_FILE");
    gmxUnsetenv("GMX_GAMD_DIH_FORCE_DEBUG_STEP");
}

TEST(GaMDDiagnosticsTest, FinalForceSnapshotKeepsValuesAndClampsCount)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    gmxSetenv("GMX_GAMD_FORCE_DEBUG_FILE", "final.dat", 1);
    gmxSetenv("GMX_GAMD_FORCE_DEBUG_STEP", "7", 1);
    gmxSetenv("GMX_GAMD_FORCE_DEBUG_BEGIN", "1", 1);
    gmxSetenv("GMX_GAMD_FORCE_DEBUG_COUNT", "2147483647", 1);
    {
        GaMDDiagnostics           diagnostics;
        const std::array<RVec, 3> forces = { RVec(4, 0, 0), RVec(0, 8, 0), RVec(0, 0, 12) };
        diagnostics.dumpFinalForces(7, forces);
    }
    gmxUnsetenv("GMX_GAMD_FORCE_DEBUG_FILE");
    gmxUnsetenv("GMX_GAMD_FORCE_DEBUG_STEP");
    gmxUnsetenv("GMX_GAMD_FORCE_DEBUG_BEGIN");
    gmxUnsetenv("GMX_GAMD_FORCE_DEBUG_COUNT");
    const auto rows = readNumericRows("final.dat");
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0][1], 1);
    EXPECT_EQ(rows[0][3], 8);
    EXPECT_EQ(rows[1][1], 2);
    EXPECT_EQ(rows[1][4], 12);
}

TEST(GaMDDiagnosticsTest, NonFiniteEnergyStateIsRejected)
{
    const GaMDStepResult        reference;
    const std::array<double, 3> invalidValues = { std::numeric_limits<double>::quiet_NaN(),
                                                  std::numeric_limits<double>::infinity(),
                                                  -std::numeric_limits<double>::infinity() };
    for (Index valueIndex = 0; valueIndex < ssize(invalidValues); ++valueIndex)
    {
        // 六种物理量分别破坏一次，主机和设备两侧都必须拒绝。
        std::array<GaMDStepResult, 6> invalidStates = {};
        invalidStates[0].potentialEnergy            = invalidValues[valueIndex];
        invalidStates[1].dihedralEnergy             = invalidValues[valueIndex];
        invalidStates[2].scaleP                     = invalidValues[valueIndex];
        invalidStates[3].scaleD                     = invalidValues[valueIndex];
        invalidStates[4].boostP                     = invalidValues[valueIndex];
        invalidStates[5].boostD                     = invalidValues[valueIndex];
        for (Index stateIndex = 0; stateIndex < ssize(invalidStates); ++stateIndex)
        {
            EXPECT_THROW_GMX(
                    validateGaMDGpuShadowEnergy(MDLogger{}, 1, reference, invalidStates[stateIndex]),
                    SimulationInstabilityError);
            EXPECT_THROW_GMX(validateGaMDGpuShadowEnergy(MDLogger{}, 1, invalidStates[stateIndex], reference),
                             SimulationInstabilityError);
        }
    }
}

TEST(GaMDDiagnosticsTest, NonFiniteVirialComponentsAreRejected)
{
    tensor                    reference     = {};
    tensor                    candidate     = {};
    const std::array<real, 3> invalidValues = { std::numeric_limits<real>::quiet_NaN(),
                                                std::numeric_limits<real>::infinity(),
                                                -std::numeric_limits<real>::infinity() };
    for (Index valueIndex = 0; valueIndex < ssize(invalidValues); ++valueIndex)
    {
        for (int componentIndex = 0; componentIndex < DIM * DIM; ++componentIndex)
        {
            candidate[componentIndex / DIM][componentIndex % DIM] = invalidValues[valueIndex];
            EXPECT_THROW_GMX(validateGaMDGpuShadowVirial(MDLogger{}, 1, reference, candidate),
                             SimulationInstabilityError);
            candidate[componentIndex / DIM][componentIndex % DIM] = 0;
            reference[componentIndex / DIM][componentIndex % DIM] = invalidValues[valueIndex];
            EXPECT_THROW_GMX(validateGaMDGpuShadowVirial(MDLogger{}, 1, reference, candidate),
                             SimulationInstabilityError);
            reference[componentIndex / DIM][componentIndex % DIM] = 0;
        }
    }
}

TEST(GaMDDiagnosticsTest, NonFiniteForcesAndExcessiveDifferencesAreRejected)
{
    const std::array<RVec, 1> referenceForces = { RVec(0, 0, 0) };
    std::array<RVec, 1>       candidateForces = { RVec(0, 0, 0) };
    candidateForces[0][ZZ]                    = std::numeric_limits<real>::quiet_NaN();
    EXPECT_THROW_GMX(validateGaMDGpuShadowForces(
                             MDLogger{}, "test", 1, referenceForces, candidateForces, 0.005, 0.0001),
                     SimulationInstabilityError);
    EXPECT_THROW_GMX(validateGaMDGpuShadowForces(
                             MDLogger{}, "test", 1, candidateForces, referenceForces, 0.005, 0.0001),
                     SimulationInstabilityError);
    candidateForces[0][ZZ] = 1;
    EXPECT_THROW_GMX(validateGaMDGpuShadowForces(
                             MDLogger{}, "test", 1, referenceForces, candidateForces, 0.005, 0.0001),
                     SimulationInstabilityError);

    GaMDStepResult candidateEnergy;
    candidateEnergy.potentialEnergy = 1;
    EXPECT_THROW_GMX(validateGaMDGpuShadowEnergy(MDLogger{}, 1, GaMDStepResult{}, candidateEnergy),
                     SimulationInstabilityError);
    tensor referenceVirial  = {};
    tensor candidateVirial  = {};
    candidateVirial[ZZ][ZZ] = 1;
    EXPECT_THROW_GMX(validateGaMDGpuShadowVirial(MDLogger{}, 1, referenceVirial, candidateVirial),
                     SimulationInstabilityError);
}

TEST(GaMDDiagnosticsTest, FiniteShadowsWithinExistingTolerancesAreAccepted)
{
    GaMDStepResult candidateEnergy;
    candidateEnergy.potentialEnergy = 0.1;
    candidateEnergy.dihedralEnergy  = 0.0005;
    candidateEnergy.scaleP += 0.00001;
    candidateEnergy.scaleD -= 0.00001;
    candidateEnergy.boostP = 0.05;
    validateGaMDGpuShadowEnergy(MDLogger{}, 1, GaMDStepResult{}, candidateEnergy);
    tensor referenceVirial  = {};
    tensor candidateVirial  = {};
    candidateVirial[ZZ][ZZ] = 0.005_real;
    validateGaMDGpuShadowVirial(MDLogger{}, 1, referenceVirial, candidateVirial);
    const std::array<RVec, 1> referenceForces = { RVec(0, 0, 0) };
    const std::array<RVec, 1> candidateForces = { RVec(0.0001_real, 0, 0) };
    validateGaMDGpuShadowForces(MDLogger{}, "test", 1, referenceForces, candidateForces, 0.005, 0.0001);
}

TEST(GaMDParameterTest, StageBoundariesAreCheckedBeforeAdding)
{
    GaMDParameters parameters;
    parameters.conventionalPrepEnd = 0;
    parameters.conventionalEnd     = std::numeric_limits<int64_t>::max() - 1;
    parameters.boostPrepLength     = 0;
    parameters.boostLength         = 1;
    parameters.averagingWindow     = 1;
    EXPECT_TRUE(gaMDStageParameterError(parameters).empty());
    parameters.boostLength = 2;
    EXPECT_NE(gaMDStageParameterError(parameters).find("64-bit"), std::string::npos);
    parameters.conventionalEnd = 20;
    parameters.boostLength     = 20;
    parameters.averagingWindow = 0;
    EXPECT_NE(gaMDStageParameterError(parameters).find("ntave>0"), std::string::npos);
    parameters.averagingWindow = 3;
    EXPECT_NE(gaMDStageParameterError(parameters).find("multiples of ntave"), std::string::npos);
}

TEST_F(GaMDTest, FreshInputRejectsStageAndRunLengthOverflow)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\niE 1\niEP 1\nreweight_nst 50\nsigma0P 6\n"
                 "ntcmdprep 0\nntcmd 9223372036854775806\n"
                 "ntebprep 0\nnteb 2\nntave 1\n";
    }
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "64-bit");
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\niE 1\niEP 1\nreweight_nst 50\nsigma0P 6\n"
                 "ntcmdprep 0\nntcmd 2\nntebprep 0\nnteb 2\nntave 2\n";
    }
    gaMDModule_->prepareStep(0);
    GMX_EXPECT_DEATH_IF_SUPPORTED(
            gaMDModule_->warnIfRunTooShort(std::numeric_limits<int64_t>::max() - 1, 2), "64-bit");
}

TEST_F(GaMDTest, MissingTrainingAndSingleSampleWindowsCannotEnterProduction)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    for (int window : { 1, 2 })
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\niE 1\niEP 1\nreweight_nst 1\nsigma0P 6\n"
              << "ntcmdprep 0\nntcmd 2\nntebprep 0\nnteb 2\nntave " << window << "\n";
        input.close();
        if (window == 1)
        {
            GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "ntave >= 2");
        }
    }
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(5), "skips training");
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(5, false, true), "No valid GaMD restart");
    // 从头训练但能量恒定，也不能用零力常数悄悄进入生产。
    for (int step = 1; step <= 4; ++step)
    {
        gaMDModule_->prepareStep(step);
        gaMDModule_->finalizeCurrentStep(step, 8.0, 0.0);
    }
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(5), "positive trained force constant");
}

TEST_F(GaMDTest, RejectsUnaccountedLegacyStatisticsBeforeProduction)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\niE 1\niEP 1\nreweight_nst 1\nsigma0P 6\n"
              << "ntcmdprep 0\nntcmd 2\nntebprep 0\nnteb 2\nntave 2\n";
        std::ofstream backup("gamd-restart-prev.dat");
        backup << "version 3\nsaved_step 4\nproduction_restart 0\n"
               << "params 1 1 1 1 0 2 0 2 2 1 25.104 25.104\n"
               << "windowP 1 4 0\nwindowD 0 0 0\n"
               << "statP 10 0 5 5 0 3 10 1 0.1\n"
               << "statD -1e99 1e99 0 0.001 0 0 0 0 0\n";
    }
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(5, false, true),
                                  "legacy statistics step");
    // 旧快照仍能从原步骤回放，产生新的完整训练状态。
    gaMDModule_->prepareStep(4, false, true);
    gaMDModule_->finalizeCurrentStep(4, 30.0, 0.0);
    EXPECT_DOUBLE_EQ(gaMDModule_->prepareStep(5).bias.thresholdP, 30.0);
}

TEST_F(GaMDTest, NumericPrefixAtEndOfFileIsNotACompleteCheckpointRow)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    writeGaMDProductionInput(c_validGaMDRestart);
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\nirest_gamd 1\niE 1\niEP 1\nreweight_nst 1\nsigma0P 6\n";
        std::ofstream record("gamd-reweight.dat");
        record << "1 9 0 0 1 1 1 0 0\n1 10 0 0 1 1 1 0 1";
    }
    gaMDModule_->prepareStep(10, false, true);
    gaMDModule_->finalizeCurrentStep(10, 8.0, 0.0);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), 2);
    const auto last = readLastNumericColumns("gamd-reweight.dat");
    ASSERT_EQ(last.size(), 9U);
    EXPECT_NEAR(last[7], 0.2 / 4.184, 1e-9);
    EXPECT_DOUBLE_EQ(last[8], 0.0);
}

TEST_F(GaMDTest, TruncatedRestartNumberCannotOverrideAnIntactBackup)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    // 主文件在最后一个力常数中途结束，剩余的数字仍能解析为正数。
    std::string broken = c_validGaMDRestart.substr(0, c_validGaMDRestart.find("statP"));
    broken += "statD -1e99 1e99 0 0.001 0 0 0 0 0\nstatP 10 0 5 2 0 2 10 1 0.05";
    writeGaMDProductionInput(broken);
    GaMDDiagnostics diagnostics;
    GaMDRuntime     runtime(diagnostics);
    EXPECT_THROW_GMX(runtime.prepareStep(0, false), InconsistentInputError);
    std::ofstream("gamd-restart-prev.dat") << c_validGaMDRestart;
    EXPECT_DOUBLE_EQ(gaMDModule_->prepareStep(10, false, true).bias.kP, 0.1);
}

TEST_F(GaMDTest, MissingPastColumnRequiresAnIntactCopyOfThatStep)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    writeGaMDProductionInput(c_validGaMDRestart);
    const std::string partial = "1 9 0 0 1 1 1 0";
    std::ofstream("gamd-reweight.dat") << partial;
    GaMDDiagnostics diagnostics;
    GaMDRuntime     runtime(diagnostics);
    EXPECT_THROW_GMX(runtime.prepareStep(10, false, true), InconsistentInputError);
    EXPECT_EQ(TextReader::readFileToString(std::filesystem::path("gamd-reweight.dat")), partial);

    // 同一步后面还有完整副本时可以去重，只保留完整行。
    std::ofstream("gamd-reweight.dat", std::ios::app) << "\n1 9 0 0 1 1 1 0 2\n";
    gaMDModule_->prepareStep(10, false, true);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), 1);
    EXPECT_EQ(readLastNumericColumns("gamd-reweight.dat").at(8), 2);
}

TEST_F(GaMDTest, StepNumberCutByPowerLossDoesNotBlockContinuation)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    writeGaMDProductionInput(c_validGaMDRestart);
    // 第 15 步只写到步号的第一位，不能当成残缺的第 1 步。
    std::ofstream("gamd-reweight.dat") << "1 9 0 0 1 1 1 0 0\n1 1";
    gaMDModule_->prepareStep(10, false, true);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), 1);
    EXPECT_EQ(readLastNumericColumns("gamd-reweight.dat").at(1), 9);
}

TEST_F(GaMDTest, DelimitedPastStepCannotBeDiscardedAsACutNumber)
{
    TestFileManager fileManager;
    for (const char* filename : { "gamd-reweight.dat", "gamd-para.dat" })
    {
        ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                         / TestFileManager::getTestSpecificFileNameRoot());
        writeGaMDProductionInput(c_validGaMDRestart);
        GaMDDiagnostics diagnostics;
        for (const std::string damaged : { "1 8\n", "1 8 \t" })
        {
            std::ofstream(filename) << damaged;
            GaMDRuntime runtime(diagnostics);
            EXPECT_THROW_GMX(runtime.prepareStep(10, false, true), InconsistentInputError);
            EXPECT_EQ(TextReader::readFileToString(std::filesystem::path(filename)), damaged);
        }
    }
}

TEST_F(GaMDTest, EmptyOutputFilesStillGetTheirHeader)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    writeGaMDProductionInput(c_validGaMDRestart);
    std::ofstream("gamd.in")
            << "igamd 1\nirest_gamd 1\niE 1\niEP 1\nreweight_nst 1\npara_nst 1\nsigma0P 6\n";
    // 文件刚建好、表头还没写进去就被强杀，留下的是空文件。
    std::ofstream("gamd-reweight.dat") << "";
    std::ofstream("gamd-para.dat") << "";
    gaMDModule_->prepareStep(10, false, true);
    gaMDModule_->finalizeCurrentStep(10, 8.0, 0.0);
    for (const char* filename : { "gamd-reweight.dat", "gamd-para.dat" })
    {
        const std::string text = TextReader::readFileToString(std::filesystem::path(filename));
        EXPECT_EQ(text.substr(0, 7), "# GaMD ") << filename;
        EXPECT_EQ(countNumericRows(filename), 1) << filename;
    }
}

TEST_F(GaMDTest, MissingWeightsBeforeTheCheckpointAreReported)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    // 快照每 4 步输出一次，从第 10 步续跑以前应有第 8 步。
    writeGaMDProductionInput(productionRestartWithInterval(4));
    for (const std::string rows : { "", "4 4 0 0 1 1 1 0 0\n", "4 4 0 0 1 1 1 0 0\n4 8 0 0 1 1 1 0 0\n" })
    {
        if (!rows.empty())
        {
            std::ofstream("gamd-reweight.dat") << rows;
        }
        LoggerTestHelper log;
        if (rows.find("4 8 ") != std::string::npos)
        {
            log.expectNoEntries(MDLogger::LogLevel::Warning);
        }
        else
        {
            log.expectEntryMatchingRegex(MDLogger::LogLevel::Warning, rows.empty() ? "step 8.*is none" : "step 8.*is 4");
        }
        GaMDDiagnostics diagnostics;
        diagnostics.setLogger(log.logger());
        GaMDRuntime runtime(diagnostics);
        runtime.prepareStep(10, false, true);
    }
}

TEST_F(GaMDTest, ReplayRowDoesNotHideMissingWeightHistory)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    const std::string      restart = productionRestartWithInterval(1);
    std::ofstream("gamd-reweight.dat") << "1 10 0 0 1 1 1 0 0\n";
    // 第 10 步可以重放，第 9 步不能。进度注释损坏只影响提示的确定性。
    for (const std::string hint : { "9", "bad", "10", "9 11" })
    {
        writeGaMDProductionInput(restart + "# reweight_before_saved_step " + hint + "\n");
        LoggerTestHelper log;
        const char* expected = hint == "9" ? "is incomplete.*step 9" : "may be incomplete.*step 9";
        log.expectEntryMatchingRegex(MDLogger::LogLevel::Warning, expected);
        GaMDDiagnostics diagnostics;
        diagnostics.setLogger(log.logger());
        GaMDRuntime run(diagnostics);
        run.prepareStep(10, false, true);
    }

    // 旧快照落后一步时，保存步的行可能已在转生产时移除。只要求第 9 步。
    writeGaMDProductionInput(restart + "# reweight_before_saved_step 9\n");
    std::ofstream("gamd-reweight.dat") << "1 9 0 0 1 1 1 0 0\n";
    LoggerTestHelper log;
    log.expectNoEntries(MDLogger::LogLevel::Warning);
    GaMDDiagnostics diagnostics;
    diagnostics.setLogger(log.logger());
    GaMDRuntime lagged(diagnostics);
    lagged.prepareStep(11, false, true);
}

TEST_F(GaMDTest, RestartDoesNotExtrapolateTheOutputIntervalIntoThePast)
{
    TestFileManager fileManager;
    for (const int start : { 0, 101 })
    {
        ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                         / TestFileManager::getTestSpecificFileNameRoot());
        writeGaMDProductionInput(c_validGaMDRestart);
        LoggerTestHelper log;
        log.expectNoEntries(MDLogger::LogLevel::Warning);
        GaMDDiagnostics diagnostics;
        diagnostics.setLogger(log.logger());
        const auto segment = [&](int first, int last, bool continuation)
        {
            GaMDRuntime run(diagnostics);
            for (int step = first; step <= last; ++step)
            {
                run.setCheckpointingThisStep(step == last);
                run.prepareStep(step, false, step == first && continuation);
                run.finalizeCurrentStep(step, 8.0, 0.0, nullptr);
                run.writeRestartState(step);
            }
        };
        const int checkpoint = start == 0 ? 10 : 110;
        segment(start, checkpoint, false);
        // 间隔从 50 改成 4。两次起跑都还没写过权重，下一条应在 12 或 112。
        std::ofstream("gamd.in")
                << "igamd 1\nirest_gamd 1\niE 1\niEP 1\nreweight_nst 4\nsigma0P 6\n";
        segment(checkpoint, checkpoint + 1, true);
        segment(checkpoint + 1, checkpoint + 2, true);
        ASSERT_EQ(countNumericRows("gamd-reweight.dat"), 1);
        EXPECT_EQ(readLastNumericColumns("gamd-reweight.dat").at(1), checkpoint + 2);
        // 首条权重恰好是检查点行。重放可以补回该行，不应报警。
        std::ofstream("gamd-reweight.dat") << "";
        segment(checkpoint + 2, checkpoint + 2, true);
        EXPECT_EQ(countNumericRows("gamd-reweight.dat"), 1);
    }
}

TEST_F(GaMDTest, OnlyTrainingSnapshotsAreReportedAsUnfinishedTraining)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    // 用生产快照开始新的一段：第 10 步是生产的步号，与训练长度无关。
    writeGaMDProductionInput(c_validGaMDRestart);
    LoggerTestHelper productionLog;
    productionLog.expectNoEntries(MDLogger::LogLevel::Warning);
    GaMDDiagnostics productionDiagnostics;
    productionDiagnostics.setLogger(productionLog.logger());
    GaMDRuntime production(productionDiagnostics);
    production.prepareStep(0, false);

    // 训练停在第三阶段就改成 irest_gamd=1 续跑，应当提醒。
    std::string restart = c_validGaMDRestart;
    const std::string productionStep = "saved_step 10\nproduction_restart 1";
    restart.replace(restart.find(productionStep),
                    productionStep.size(),
                    "saved_step 25\nproduction_restart 0");
    writeGaMDProductionInput(restart);
    LoggerTestHelper trainingLog;
    trainingLog.expectEntryMatchingRegex(MDLogger::LogLevel::Warning, "before the adaptive boost-stat stage ended");
    GaMDDiagnostics trainingDiagnostics;
    trainingDiagnostics.setLogger(trainingLog.logger());
    GaMDRuntime training(trainingDiagnostics);
    training.prepareStep(25, false, true);
}

TEST_F(GaMDTest, NonFiniteRowsNeedAValidCopyOrReplay)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    writeGaMDProductionInput(c_validGaMDRestart);
    std::ofstream("gamd.in")
            << "igamd 1\nirest_gamd 1\niE 1\niEP 1\nreweight_nst 1\npara_nst 1\nsigma0P 6\n";
    GaMDDiagnostics   diagnostics;
    const std::string unused = " nan nan nan nan nan nan nan\n";
    const std::string past   = "1 9 5 10 0 5 2 10 1 0.1" + unused;

    // 过去的重加权行不允许有非有限值，启用的总势能列也不能借用二面角的占位符。
    for (const char* invalid : { "nan", "inf", "-inf" })
    {
        std::ofstream("gamd-reweight.dat") << "1 9 0 0 1 1 1 0 " << invalid << "\n";
        GaMDRuntime weights(diagnostics);
        EXPECT_THROW_GMX(weights.prepareStep(10, false, true), InconsistentInputError);
        std::ofstream("gamd-reweight.dat") << "1 9 0 0 1 1 1 0 0\n";
        std::ofstream("gamd-para.dat") << "1 9 5 10 0 5 2 10 1 " << invalid << unused;
        GaMDRuntime parameters(diagnostics);
        EXPECT_THROW_GMX(parameters.prepareStep(10, false, true), InconsistentInputError);
    }

    // 先遇到坏行也必须保留后面的好副本；检查点行可以用本步计算结果补写。
    std::ofstream("gamd-reweight.dat")
            << "1 9 0 0 1 1 1 nan 0\n1 9 0 0 1 1 1 2 0\n1 10 0 0 inf 1 1 0 0\n";
    std::ofstream("gamd-para.dat") << past << "1 10 5 10 0 5 2 10 1 nan" << unused;
    gaMDModule_->prepareStep(10, false, true);
    gaMDModule_->finalizeCurrentStep(10, 8.0, 0.0);
    const auto rows = readNumericRows("gamd-reweight.dat");
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_DOUBLE_EQ(rows[0].at(7), 2);
    EXPECT_NEAR(rows[1].at(7), 0.2 / 4.184, 1e-9);
    EXPECT_EQ(countNumericRows("gamd-para.dat"), 2);
    EXPECT_DOUBLE_EQ(readLastNumericColumns("gamd-para.dat").at(9), 0.1);
}

TEST_F(GaMDTest, TrainingWindowCountDependsOnSnapshotTiming)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    std::ofstream("gamd.in")
            << "igamd 3\niE 1\niEP 1\niED 1\nreweight_nst 1\nsigma0P 6\nsigma0D 6\n"
            << "ntcmdprep 0\nntcmd 4\nntebprep 0\nnteb 4\nntave 4\n";
    const std::string state =
            "saved_step 6\nproduction_restart 0\nparams 3 1 1 1 0 4 0 4 4 1 25.104 25.104\n"
            "statP 10 0 5 2 0 6 10 1 0.1\nstatD 5 0 2 1 0 6 5 1 0.2\n";
    const std::string current = "version 4\nreplay_bias 9 0.1 4 0.2\n" + state;
    GaMDDiagnostics   diagnostics;

    // 第六步的旧版快照只含第五步，v4 必须同时含第五、六步。
    std::ofstream("gamd-restart.dat") << "version 3\n" << state << "windowP 2 5 2\nwindowD 2 2 1\n";
    GaMDRuntime legacy(diagnostics);
    EXPECT_THROW_GMX(legacy.prepareStep(6, false, true), InconsistentInputError);
    std::ofstream("gamd-restart.dat") << current << "windowP 0 0 0\nwindowD 2 2 1\n";
    GaMDRuntime missingPotential(diagnostics);
    EXPECT_THROW_GMX(missingPotential.prepareStep(6, false, true), InconsistentInputError);
    std::ofstream("gamd-restart.dat") << current << "windowP 2 5 2\nwindowD 1 2 0\n";
    GaMDRuntime missingDihedral(diagnostics);
    EXPECT_THROW_GMX(missingDihedral.prepareStep(6, false, true), InconsistentInputError);

    // 坏主文件不能挡住同一步的完整备份，重放时先取备份的步首偏置。
    std::ofstream("gamd-restart-prev.dat") << "version 4\nreplay_bias 8 0.1 3 0.2\n"
                                           << state << "windowP 2 5 2\nwindowD 2 2 1\n";
    const auto bias = gaMDModule_->prepareStep(6, false, true).bias;
    EXPECT_DOUBLE_EQ(bias.thresholdP, 8);
    EXPECT_DOUBLE_EQ(bias.thresholdD, 3);
}

TEST_F(GaMDTest, RejectsInconsistentProductionBiasBeforeRepairingText)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    GaMDDiagnostics        diagnostics;
    // 故障只在一个数字上，文件格式、步号和其余字段均正确。
    const std::string futureRow = "1 11 0 0 1 1 1 0 0\n";
    std::ofstream("gamd-reweight.dat") << futureRow;
    for (const auto* invalid : { "9 1 0.1", "10 0.5 0.1", "10 1 0.01", "10 1 0" })
    {
        std::string restart = c_validGaMDRestart;
        restart.replace(restart.find("10 1 0.1"), std::string("10 1 0.1").size(), invalid);
        writeGaMDProductionInput(restart);
        GaMDRuntime runtime(diagnostics);
        EXPECT_THROW_GMX(runtime.prepareStep(10, false, true), InconsistentInputError);
        EXPECT_EQ(TextReader::readFileToString(std::filesystem::path("gamd-reweight.dat")), futureRow);
    }

    // 只有确认备份可用后，才按检查点清理后续行。
    std::ofstream("gamd-restart-prev.dat") << c_validGaMDRestart;
    EXPECT_DOUBLE_EQ(gaMDModule_->prepareStep(10, false, true).bias.kP, 0.1);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), 0);
}

TEST_F(GaMDTest, RestoresUpperFallbackAndRetainedBias)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    GaMDDiagnostics        diagnostics;
    std::ofstream("gamd.in") << "igamd 1\nirest_gamd 1\niE 1\niEP 2\nreweight_nst 1\nsigma0P 6\n";
    const std::string header =
            "version 3\nsaved_step 10\nproduction_restart 1\nparams 1 1 2 1 0 2 0 2 2 1 25.104 "
            "25.104\n"
            "windowP 0 0 0\nwindowD 0 0 0\nstatD -1e99 1e99 0 0.001 0 0 0 0 0\n";
    // 上界 k0=0.5，阈值大于最大值。标准差变小后，合法结果改为下界。
    std::ofstream("gamd-restart.dat") << header << "statP 100 0 50 33.472 0 8 200 0.5 0.005\n";
    GaMDRuntime upper(diagnostics);
    EXPECT_DOUBLE_EQ(upper.prepareStep(0, false).bias.thresholdP, 200);
    std::ofstream("gamd-restart.dat") << header << "statP 100 0 50 20 0 8 100 1 0.01\n";
    GaMDRuntime fallback(diagnostics);
    EXPECT_DOUBLE_EQ(fallback.prepareStep(0, false).bias.kP, 0.01);

    // 新窗口的能量全相同，即使最大值变化也要保留先前的参数。
    std::ofstream("gamd-restart.dat") << header << "statP 110 0 110 0 0 10 100 1 0.01\n";
    GaMDRuntime retained(diagnostics);
    EXPECT_DOUBLE_EQ(retained.prepareStep(0, false).bias.thresholdP, 100);
}

TEST_F(GaMDTest, ChecksWindowMomentsAndReplayOnlyWhenUsed)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    std::ofstream("gamd.in") << "igamd 2\niE 1\niED 1\nreweight_nst 1\nsigma0D 6\n"
                             << "ntcmdprep 0\nntcmd 4\nntebprep 0\nnteb 4\nntave 4\n";
    const std::string header =
            "version 4\nproduction_restart 0\nparams 2 1 1 1 0 4 0 4 4 1 25.104 25.104\n"
            "windowP 0 0 0\nstatP -1e99 1e99 0 0.001 0 0 0 0 0\n";
    GaMDDiagnostics diagnostics;
    // 各窗口的样本数与步号相符，只有均值、M2 或步首力常数不合理。
    struct WindowCase
    {
        int         step;
        const char* fields;
    };
    const WindowCase invalidWindows[] = { { 4, "windowD 0 0 1\nreplay_bias 0 0 0 0\n" },
                                          { 5, "windowD 1 3 1\nreplay_bias 0 0 10 0.1\n" },
                                          { 6, "windowD 2 12 2\nreplay_bias 0 0 10 0.1\n" },
                                          { 6, "windowD 2 -2 2\nreplay_bias 0 0 10 0.1\n" },
                                          { 6, "windowD 2 5 2\nreplay_bias 0 0 10 0\n" },
                                          { 6, "windowD 2 5 2\nreplay_bias 0 0 0 0\n" } };
    for (const auto& [step, fields] : invalidWindows)
    {
        SCOPED_TRACE(fields);
        std::ofstream("gamd-restart.dat") << header << "saved_step " << step << "\n"
                                          << fields << "statD 10 0 5 2 0 " << step << " 10 1 0.1\n";
        GaMDRuntime runtime(diagnostics);
        EXPECT_THROW_GMX(runtime.prepareStep(step, false, true), InconsistentInputError);
    }

    // 下一步不再重放第六步；窗口边界也可能刚刚首次学到非零偏置。
    std::ofstream("gamd-restart.dat") << header << "saved_step 6\nwindowD 2 5 2\n"
                                      << "replay_bias 0 0 0 0\nstatD 10 0 5 2 0 6 10 1 0.1\n";
    GaMDRuntime next(diagnostics);
    EXPECT_DOUBLE_EQ(next.prepareStep(7, false, true).bias.kD, 0.1);
    std::ofstream("gamd-restart.dat") << header << "saved_step 8\nwindowD 0 0 0\n"
                                      << "replay_bias 0 0 0 0\nstatD 10 0 5 2 0 8 10 1 0.1\n";
    GaMDRuntime boundary(diagnostics);
    EXPECT_DOUBLE_EQ(boundary.prepareStep(8, false, true).bias.kD, 0);
    EXPECT_DOUBLE_EQ(boundary.prepareStep(9, false).bias.kD, 0.1);
}

TEST_F(GaMDTest, OnlyEnabledThresholdAndSigmaMustMatch)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    GaMDDiagnostics        diagnostics;
    std::string            restart  = c_validGaMDRestart;
    const std::string      original = "params 1 1 1 1 10 20 10 20 10 50 25.104 25.104";
    restart.replace(restart.find(original),
                    original.size(),
                    "params 1 1 1 2 10 20 10 20 10 50 25.104 16.736");
    writeGaMDProductionInput(restart);
    GaMDRuntime single(diagnostics);
    EXPECT_DOUBLE_EQ(single.prepareStep(0, false).bias.kP, 0.1);

    // 未使用的二面角选项可以省略，但启用的总势能模式或标准差变化必须报错。
    for (const auto* activeSettings : { "iEP 2\nsigma0P 6\n", "iEP 1\nsigma0P 4\n" })
    {
        std::ofstream("gamd.in") << "igamd 1\nirest_gamd 1\niE 1\nreweight_nst 1\n"
                                 << activeSettings;
        GaMDRuntime changed(diagnostics);
        EXPECT_THROW_GMX(changed.prepareStep(0, false), InconsistentInputError);
    }
}

TEST_F(GaMDTest, VersionOneTrainingCanOnlyResumeWithAnEmptyWindow)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    std::ofstream("gamd.in") << "igamd 1\niE 1\niEP 1\nreweight_nst 1\nsigma0P 6\n"
                             << "ntcmdprep 0\nntcmd 4\nntebprep 0\nnteb 4\nntave 2\n";
    const std::string state =
            "params 1 1 1 1 0 4 0 4 2 1 25.104 25.104\n"
            "statP 10 0 5 2 0 2 0 0 0\nstatD -1e99 1e99 0 0.001 0 0 0 0 0\n";
    // 第四步求力前缺少第三步样本；第三步本身则从空窗口开始。
    std::ofstream("gamd-restart.dat") << "version 1\nsaved_step 4\n" << state;
    GaMDDiagnostics diagnostics;
    GaMDRuntime     runtime(diagnostics);
    EXPECT_THROW_GMX(runtime.prepareStep(4, false, true), InconsistentInputError);
    std::ofstream("gamd-restart.dat") << "version 1\nsaved_step 3\n" << state;
    gaMDModule_->prepareStep(3, false, true);
    gaMDModule_->finalizeCurrentStep(3, 1, 0);
    gaMDModule_->prepareStep(4);
    gaMDModule_->finalizeCurrentStep(4, 9, 0);
    EXPECT_DOUBLE_EQ(gaMDModule_->prepareStep(5).bias.kP, 0.1);
}

TEST_F(GaMDTest, TransferRegeneratesBothRowsOnlyAfterAFiniteBias)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    std::ofstream("gamd.in")
            << "igamd 1\nirest_gamd 1\niE 1\niEP 1\nreweight_nst 1\npara_nst 1\nsigma0P 6\n";
    std::ofstream("gamd-restart.dat")
            << "version 4\nsaved_step 4\nproduction_restart 0\n"
            << "params 1 1 1 1 0 2 0 2 2 1 25.104 25.104\nreplay_bias 10 0.1 0 0\n"
            << "windowP 0 0 0\nwindowD 0 0 0\nstatP 20 0 10 5 0 4 20 1 0.05\n"
            << "statD -1e99 1e99 0 0.001 0 0 0 0 0\n";
    const std::string oldWeights    = "1 3 0 0 1 1 1 0 0\n1 4 0 0 1 1 1 0 0\n";
    const std::string oldParameters = "1 4 4 20 0 10 5 20 1 0.05 0 0 0 0 0 0 0\n";
    std::ofstream("gamd-reweight.dat") << oldWeights;
    std::ofstream("gamd-para.dat") << oldParameters;

    // 能量无效而退出时，不能因为切换阶段就破坏训练记录。
    GaMDDiagnostics diagnostics;
    GaMDRuntime     runtime(diagnostics);
    runtime.prepareStep(4, false, true);
    EXPECT_THROW_GMX(runtime.finalizeCurrentStep(4, std::numeric_limits<double>::quiet_NaN(), 0, nullptr),
                     SimulationInstabilityError);
    EXPECT_EQ(TextReader::readFileToString(std::filesystem::path("gamd-reweight.dat")), oldWeights);
    EXPECT_EQ(TextReader::readFileToString(std::filesystem::path("gamd-para.dat")), oldParameters);

    // 新参数给出 s=-0.2 和 B=14.4 kJ/mol。负权重照常写出，保留第三步，第四步只写一次。
    gaMDModule_->prepareStep(4, false, true);
    gaMDModule_->finalizeCurrentStep(4, -4, 0);
    EXPECT_EQ(countNumericRows("gamd-para.dat"), 1);
    EXPECT_EQ(readLastNumericColumns("gamd-para.dat").at(2), 5);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), 2);
    const auto weights = readLastNumericColumns("gamd-reweight.dat");
    EXPECT_NEAR(weights.at(4), -0.2, 1e-9);
    EXPECT_NEAR(weights.at(7), 14.4 / 4.184, 1e-9);
}

TEST_F(GaMDTest, ProductionKeepsTheQuadraticBelowTheTrainingFloor)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    writeGaMDProductionInput(c_validGaMDRestart);
    // 快照给出 E=10、k=0.1 和 Vmin=0，所以原始权重是 0.1V。
    const std::array<double, 6> energies = { 0.05, 0.0, -0.09, -5.0, -6.0, 5.0 };
    // 只有第四个能量明显低于训练最低值；之后不再重复提醒。
    LoggerTestHelper log;
    log.expectEntryMatchingRegex(MDLogger::LogLevel::Warning,
                                 "total-potential raw force weight is below -0.01 at step 200");
    GaMDDiagnostics diagnostics;
    diagnostics.setLogger(log.logger());
    GaMDRuntime runtime(diagnostics);
    for (Index sample = 0; sample < ssize(energies); ++sample)
    {
        const int64_t step = 50 * (sample + 1);
        runtime.prepareStep(step, false);
        runtime.finalizeCurrentStep(step, energies[sample], 0.0, nullptr);
        EXPECT_NEAR(runtime.stepResult().scaleP, 0.1 * energies[sample], 1e-15);
    }
    const auto rows = readNumericRows("gamd-reweight.dat");
    ASSERT_EQ(rows.size(), energies.size());
    for (Index sample = 0; sample < ssize(energies); ++sample)
    {
        const double difference = 10.0 - energies[sample];
        EXPECT_NEAR(rows[sample].at(4), 1.0 - 0.1 * difference, 1e-9);
        EXPECT_NEAR(rows[sample].at(7), 0.05 * difference * difference / 4.184, 1e-9);
    }
}

TEST_F(GaMDTest, DeferredProductionSamplesUseRawWeightsAndWarnOnce)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    writeGaMDProductionInput(c_validGaMDRestart);
    LoggerTestHelper log;
    log.expectEntryMatchingRegex(MDLogger::LogLevel::Warning, "is below -0.01 at step 75");
    GaMDDiagnostics diagnostics;
    diagnostics.setLogger(log.logger());
    GaMDRuntime runtime(diagnostics);
    runtime.setBufferedProductionOutputEnabled(true);

    // 第 75 步不写文本记录，但它的权重仍要检查；第 100 步越界不再重复提醒。
    const std::array<int64_t, 3>         steps    = { 50, 75, 100 };
    const std::array<real, 3>            energies = { 0, -5, -4 };
    std::vector<std::array<real, F_NRE>> samples(steps.size());
    for (std::size_t sample = 0; sample < steps.size(); ++sample)
    {
        samples[sample].fill(0);
        samples[sample][F_LJ] = energies[sample];
    }
    runtime.prepareStep(150, false);
    runtime.finalizeCurrentStep(150, 5.0, 0.0, nullptr);
    runtime.writeBufferedProductionOutput(steps, samples, 150, nullptr);

    const auto rows = readNumericRows("gamd-reweight.dat");
    ASSERT_EQ(rows.size(), 3U);
    const std::array<double, 3> expectedSteps   = { 50, 100, 150 };
    const std::array<double, 3> expectedWeights = { 0.0, -0.4, 0.5 };
    const std::array<double, 3> expectedBoosts  = { 5.0, 9.8, 1.25 };
    for (std::size_t row = 0; row < rows.size(); ++row)
    {
        EXPECT_EQ(rows[row].at(1), expectedSteps[row]);
        EXPECT_NEAR(rows[row].at(4), expectedWeights[row], 1e-9);
        EXPECT_NEAR(rows[row].at(7), expectedBoosts[row] / 4.184, 1e-9);
    }
}

TEST_F(GaMDTest, TrainingAndProductionReportLowWeightsSeparately)
{
    TestFileManager        fileManager;
    ScopedWorkingDirectory directory(fileManager.getOutputTempDirectory()
                                     / TestFileManager::getTestSpecificFileNameRoot());
    std::ofstream("gamd.in") << "igamd 1\niE 1\niEP 1\nreweight_nst 1\nsigma0P 6\n"
                                "ntcmdprep 0\nntcmd 2\nntebprep 0\nnteb 2\nntave 2\n";
    LoggerTestHelper log;
    log.expectEntryMatchingRegex(MDLogger::LogLevel::Warning,
                                 "is below 0.01 at step 3.*held at 0.01");
    log.expectEntryMatchingRegex(MDLogger::LogLevel::Warning,
                                 "is below -0.01 at step 5.*without a limit");
    GaMDDiagnostics diagnostics;
    diagnostics.setLogger(log.logger());
    GaMDRuntime runtime(diagnostics);
    // 前两步得到 E=10、k=0.1。第 3 步在训练中触及下限，第 5 步在生产中低于训练最低值。
    const std::array<double, 5> energies       = { 0.0, 10.0, 0.05, 5.0, -1.0 };
    const std::array<double, 5> appliedWeights = { 1.0, 1.0, 0.01, 0.5, -0.1 };
    for (Index sample = 0; sample < ssize(energies); ++sample)
    {
        runtime.prepareStep(sample + 1, false);
        runtime.finalizeCurrentStep(sample + 1, energies[sample], 0.0, nullptr);
        EXPECT_NEAR(runtime.stepResult().scaleP, appliedWeights[sample], 1e-12);
    }
}

TEST_F(GaMDTest, RestartRejectsInvalidStageCounters)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory           workingDirectory(directory);
    const std::array<std::string, 4> invalidParameters = {
        "params 1 1 1 1 10 20 10 20 10 0 25.104 25.104",
        "params 1 1 1 1 10 20 10 20 0 50 25.104 25.104",
        "params 1 1 1 1 0 9223372036854775806 0 2 1 50 25.104 25.104",
        "params 1 1 1 1 10 20 10 20 3 50 25.104 25.104"
    };
    for (Index caseIndex = 0; caseIndex < ssize(invalidParameters); ++caseIndex)
    {
        std::string restart        = c_validGaMDRestart;
        const auto  parameterStart = restart.find("params ");
        const auto  parameterEnd   = restart.find('\n', parameterStart);
        restart.replace(parameterStart, parameterEnd - parameterStart, invalidParameters[caseIndex]);
        writeGaMDProductionInput(restart);
        GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "invalid");
    }
}

TEST_F(GaMDTest, ProductionRestartMayIgnoreZeroStageInput)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    writeGaMDProductionInput(c_validGaMDRestart);
    {
        std::ofstream input("gamd.in", std::ios::app);
        input << "ntcmdprep 0\nntcmd 0\nntebprep 0\nnteb 0\nntave 0\n";
    }
    const GaMDStepPlan& plan = gaMDModule_->prepareStep(0);
    EXPECT_EQ(plan.bias.stage, GaMDStage::Production);
    EXPECT_DOUBLE_EQ(plan.bias.thresholdP, 10.0);
}

TEST_F(GaMDTest, StageTransitionsPreserveNumericOutput)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\niE 1\niEP 1\nreweight_nst 1\npara_nst 1\nsigma0P 6\n"
                 "ntcmdprep 2\nntcmd 4\nntebprep 2\nnteb 4\nntave 2\n";
    }
    // 固定旧协议的阶段数字，同时覆盖每个边界的前后两侧。
    const std::array<int, 10> expectedStages = { 1, 1, 1, 2, 2, 3, 3, 4, 4, 5 };
    for (Index stepIndex = 0; stepIndex < ssize(expectedStages); ++stepIndex)
    {
        const GaMDStepPlan& plan = gaMDModule_->prepareStep(stepIndex);
        EXPECT_EQ(static_cast<int>(plan.bias.stage), expectedStages[stepIndex]);
        gaMDModule_->finalizeCurrentStep(stepIndex, stepIndex, 0);
    }
    const auto rows = readNumericRows("gamd-para.dat");
    ASSERT_EQ(rows.size(), 7U);
    for (Index rowIndex = 0; rowIndex < ssize(rows); ++rowIndex)
    {
        ASSERT_GE(rows[rowIndex].size(), 3U);
        const auto stepIndex = static_cast<Index>(rows[rowIndex][1]);
        ASSERT_LT(stepIndex, expectedStages.size());
        EXPECT_EQ(rows[rowIndex][2], expectedStages[stepIndex]);
    }
}

TEST(GaMDDiagnosticsTest, InvalidForceOverridesAreRejected)
{
    const std::array<const char*, 5> invalidValues{ "abc", "0.8junk", "nan", "inf", "1e999" };
    const std::array<const char*, 4> variableNames{ "GMX_GAMD_FORCE_OVERRIDE_SCALEP",
                                                    "GMX_GAMD_FORCE_OVERRIDE_SCALED",
                                                    "GMX_GAMD_FORCE_OVERRIDE_BOOSTP",
                                                    "GMX_GAMD_FORCE_OVERRIDE_BOOSTD" };
    for (Index variableIndex = 0; variableIndex < ssize(variableNames); variableIndex++)
    {
        gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP", "0.8", 1);
        for (Index valueIndex = 0; valueIndex < ssize(invalidValues); valueIndex++)
        {
            gmxSetenv(variableNames[variableIndex], invalidValues[valueIndex], 1);
            EXPECT_THROW_GMX(GaMDDiagnostics().forceOverrides(), InvalidInputError);
        }
        gmxUnsetenv(variableNames[variableIndex]);
    }
#if !GMX_NATIVE_WINDOWS
    // Windows 的环境变量接口把空值当作未设置，Unix 则应拒绝空字符串。
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP", "", 1);
    EXPECT_THROW_GMX(GaMDDiagnostics().forceOverrides(), InvalidInputError);
#endif
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
}

TEST(GaMDDiagnosticsTest, ValidOverridesAndIntegerValidationUseNativeConverters)
{
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP", "0.8", 1);
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALED", "0.6", 1);
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTP", "4.0", 1);
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTD", "2.0", 1);
    {
        GaMDDiagnostics           diagnostics;
        const GaMDForceOverrides& overrides = diagnostics.forceOverrides();
        EXPECT_TRUE(overrides.enabled);
        EXPECT_DOUBLE_EQ(overrides.totalScale, 0.8);
        EXPECT_DOUBLE_EQ(overrides.dihedralScale, 0.6);
        EXPECT_DOUBLE_EQ(overrides.potentialBoost, 4.0);
        EXPECT_DOUBLE_EQ(overrides.dihedralBoost, 2.0);

        // 第一次读取后配置固定；下一个模拟实例才采用新的环境值。
        gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP", "0.5", 1);
        EXPECT_DOUBLE_EQ(diagnostics.forceOverrides().totalScale, 0.8);
        EXPECT_DOUBLE_EQ(GaMDDiagnostics().forceOverrides().totalScale, 0.5);
    }
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALED");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTD");
    gmxSetenv("GMX_GAMD_FORCE_DEBUG_BEGIN", "1bad", 1);
    EXPECT_THROW(GaMDDiagnostics(), InvalidInputError);
    gmxUnsetenv("GMX_GAMD_FORCE_DEBUG_BEGIN");
}

TEST(GaMDDiagnosticsTest, UnusedOverridesDoNotAffectModuleConstruction)
{
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP", "invalid", 1);
    EXPECT_NO_THROW(GaMDMDModule());
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
}

TEST_F(GaMDTest, ForceOverrideSnapshotGovernsStagingAndHostResult)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    writeGaMDProductionInput(c_validGaMDRestart);
    gaMDModule_->setBufferedProductionOutputEnabled(true);
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP", "-0.5", 1);
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_SCALED", "1.0", 1);
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTP", "4.0", 1);
    gmxSetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTD", "2.0", 1);
    EXPECT_TRUE(gaMDModule_->prepareStep(0).requiresHostEnergy);
    EXPECT_FALSE(gaMDModule_->bufferedProductionOutputEnabled());

    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALED");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTD");
    gaMDModule_->finalizeCurrentStep(0, 1000.0, 200.0);
    EXPECT_DOUBLE_EQ(gaMDModule_->stepResult().scaleP, -0.5);
    EXPECT_DOUBLE_EQ(gaMDModule_->stepResult().scaleD, 1.0);
    EXPECT_DOUBLE_EQ(gaMDModule_->stepResult().totalBoost(), 6.0);
    EXPECT_DOUBLE_EQ(gaMDModule_->stepResult().potentialEnergy, 1000.0);
    EXPECT_DOUBLE_EQ(gaMDModule_->stepResult().dihedralEnergy, 200.0);
    EXPECT_TRUE(gaMDModule_->prepareStep(1).requiresHostEnergy);
}

TEST(GaMDModuleOwnershipTest, DiagnosticsAndDihedralBuffersAreInstanceOwned)
{
    LoggerTestHelper firstLog;
    LoggerTestHelper secondLog;
    // 每个模块只写进自己的日志目标。
    firstLog.expectEntryMatchingRegex(MDLogger::LogLevel::Info, "standard energy/log");
    secondLog.expectEntryMatchingRegex(MDLogger::LogLevel::Info, "standard energy/log");
    GaMDMDModule firstModule;
    GaMDMDModule secondModule;

    firstModule.diagnostics().setLogger(firstLog.logger());
    secondModule.diagnostics().setLogger(secondLog.logger());
    firstModule.diagnostics().logResidentEnergy();
    secondModule.diagnostics().logResidentEnergy();

    firstModule.cpuDihedralForceBuffers().forces.resize(1);
    EXPECT_TRUE(secondModule.cpuDihedralForceBuffers().forces.empty());
    // 没有 GPU executor 时也就没有影子对象。
    EXPECT_EQ(firstModule.forceShadow(), nullptr);
}

TEST(GaMDDiagnosticsTest, GpuShadowRequestsAreReadAtConstruction)
{
    gmxSetenv("GMX_GAMD_GPU_DIH_SHADOW", "1", 1);
    gmxUnsetenv("GMX_GAMD_GPU_ENERGY_SHADOW");
    const GaMDDiagnostics diagnostics;
    // 构造之后再改环境变量，查询结果仍是构造时读到的值。
    gmxUnsetenv("GMX_GAMD_GPU_DIH_SHADOW");
    gmxSetenv("GMX_GAMD_GPU_ENERGY_SHADOW", "1", 1);

    EXPECT_TRUE(diagnostics.gpuDihedralShadowRequested());
    EXPECT_FALSE(diagnostics.gpuEnergyShadowRequested());
    EXPECT_FALSE(diagnostics.finalForceOutputRequested());
    gmxUnsetenv("GMX_GAMD_GPU_ENERGY_SHADOW");
}

TEST_F(GaMDTest, Stage4PotentialStatisticsUseBoostedTotalPotential)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALED");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTD");

    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "ntcmdprep 0\n";
        output << "ntcmd 2\n";
        output << "ntebprep 0\n";
        output << "nteb 2\n";
        output << "ntave 2\n";
        output << "para_nst 1\n";
        output << "reweight_nst 1\n";
        output << "sigma0P 6.0\n";
    }

    gaMDModule_->setCheckpointingThisStep(false);

    constexpr double c_step1Potential = 0.0;
    constexpr double c_step2Potential = 10.0;
    constexpr double c_step3Potential = 0.0;
    constexpr double c_step4Potential = 0.0;
    constexpr double c_dihedralEnergy = 0.0;

    gaMDModule_->prepareStep(1);
    gaMDModule_->finalizeCurrentStep(1, c_step1Potential, c_dihedralEnergy);

    gaMDModule_->prepareStep(2);
    gaMDModule_->finalizeCurrentStep(2, c_step2Potential, c_dihedralEnergy);

    gaMDModule_->prepareStep(3);
    gaMDModule_->finalizeCurrentStep(3, c_step3Potential, c_dihedralEnergy);

    gaMDModule_->prepareStep(4);
    gaMDModule_->finalizeCurrentStep(4, c_step4Potential, c_dihedralEnergy);

    const auto columns = readLastNumericColumns("gamd-para.dat");
    ASSERT_GE(columns.size(), 10U);
    EXPECT_EQ(columns[1], 4.0);
    EXPECT_EQ(columns[2], 4.0);

    // 原始权重为 0。切点为 9.9，两个步的偏置均为 0.99 * (10 - 4.95)。
    EXPECT_REAL_EQ_TOL(columns[5], 4.9995, absoluteTolerance(1e-12));
}

TEST_F(GaMDTest, CheckpointReplayDoesNotDuplicateTextOutputForSavedStep)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALED");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTP");
    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_BOOSTD");

    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "ntcmdprep 0\n";
        output << "ntcmd 2\n";
        output << "ntebprep 0\n";
        output << "nteb 2\n";
        output << "ntave 2\n";
        output << "para_nst 1\n";
        output << "reweight_nst 1\n";
        output << "sigma0P 6.0\n";
    }

    constexpr double c_dihedralEnergy = 0.0;

    gaMDModule_->setCheckpointingThisStep(false);
    gaMDModule_->prepareStep(1);
    gaMDModule_->finalizeCurrentStep(1, 0.0, c_dihedralEnergy);
    gaMDModule_->prepareStep(2);
    gaMDModule_->finalizeCurrentStep(2, 10.0, c_dihedralEnergy);
    gaMDModule_->prepareStep(3);
    gaMDModule_->finalizeCurrentStep(3, 0.0, c_dihedralEnergy);

    // 第四步提高最大势能；续跑时必须能区分步首求力参数和步末统计量。
    gaMDModule_->setCheckpointingThisStep(true);
    const auto originalBias = gaMDModule_->prepareStep(4).bias;
    gaMDModule_->finalizeCurrentStep(4, 30.0, c_dihedralEnergy);
    gaMDModule_->writeRestartState(4);
    gaMDModule_->setCheckpointingThisStep(false);

    const Index paraRowsAfterCheckpoint     = countNumericRows("gamd-para.dat");
    const Index reweightRowsAfterCheckpoint = countNumericRows("gamd-reweight.dat");
    ASSERT_GT(paraRowsAfterCheckpoint, 0U);
    ASSERT_GT(reweightRowsAfterCheckpoint, 0U);

    auto paraColumns = readLastNumericColumns("gamd-para.dat");
    ASSERT_GT(paraColumns.size(), 1U);
    EXPECT_EQ(paraColumns[1], 4.0);

    auto reweightColumns = readLastNumericColumns("gamd-reweight.dat");
    ASSERT_GT(reweightColumns.size(), 1U);
    EXPECT_EQ(reweightColumns[1], 4.0);

    // Simulate an abrupt stop after text output advanced beyond the last
    // committed checkpoint, including a torn final record.
    gaMDModule_->prepareStep(5);
    gaMDModule_->finalizeCurrentStep(5, 15.0, c_dihedralEnergy);
    gaMDModule_->prepareStep(6);
    gaMDModule_->finalizeCurrentStep(6, 15.0, c_dihedralEnergy);

    // Simulate interruption after GaMD committed a newer restart but before
    // GROMACS replaced the older .cpt. The rotated previous restart must keep
    // the older checkpoint recoverable.
    gaMDModule_->setCheckpointingThisStep(true);
    gaMDModule_->writeRestartState(6);
    gaMDModule_->setCheckpointingThisStep(false);
    ASSERT_TRUE(std::filesystem::exists("gamd-restart-prev.dat"));
    {
        std::ofstream paraOutput("gamd-para.dat", std::ios::app);
        paraOutput << "1 7 partial\n";
        std::ofstream reweightOutput("gamd-reweight.dat", std::ios::app);
        reweightOutput << "1 7 partial\n";
    }
    EXPECT_GT(countNumericRows("gamd-para.dat"), paraRowsAfterCheckpoint);
    EXPECT_GT(countNumericRows("gamd-reweight.dat"), reweightRowsAfterCheckpoint);

    gaMDModule_ = std::make_unique<GaMDMDModule>();
    const auto replayBias = gaMDModule_->prepareStep(4, false, true).bias;
    EXPECT_DOUBLE_EQ(replayBias.thresholdP, originalBias.thresholdP);
    EXPECT_DOUBLE_EQ(replayBias.kP, originalBias.kP);
    gaMDModule_->finalizeCurrentStep(4, 30.0, c_dihedralEnergy);
    // 重算第四步时只复原求力参数，不能往已结算的窗口中再塞一次样本。
    gaMDModule_->writeRestartState(4);
    const auto replayed = TextReader::readFileToString(workDir / "gamd-restart.dat");
    EXPECT_NE(replayed.find("windowP 0 0 0\n"), std::string::npos);
    EXPECT_DOUBLE_EQ(gaMDModule_->prepareStep(5).bias.thresholdP, 30.0);

    EXPECT_EQ(countNumericRows("gamd-para.dat"), paraRowsAfterCheckpoint);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), reweightRowsAfterCheckpoint);

    gaMDModule_->finalizeCurrentStep(5, 15.0, c_dihedralEnergy);

    EXPECT_EQ(countNumericRows("gamd-para.dat"), paraRowsAfterCheckpoint + 1);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), reweightRowsAfterCheckpoint + 1);

    paraColumns = readLastNumericColumns("gamd-para.dat");
    ASSERT_GT(paraColumns.size(), 1U);
    EXPECT_EQ(paraColumns[1], 5.0);

    reweightColumns = readLastNumericColumns("gamd-reweight.dat");
    ASSERT_GT(reweightColumns.size(), 1U);
    EXPECT_EQ(reweightColumns[1], 5.0);
}

TEST_F(GaMDTest, StageExportsPreserveTheLastNativeCheckpoint)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\niE 1\niEP 1\nntcmdprep 0\nntcmd 2\nntebprep 0\nnteb 2\n"
              << "ntave 2\nreweight_nst 1\nsigma0P 6.0\n";
    }

    // 只有第 1 步的原生检查点落盘；第 2、4 步分别自动导出阶段参数。
    for (int step = 1; step <= 4; ++step)
    {
        gaMDModule_->setCheckpointingThisStep(step == 1);
        gaMDModule_->prepareStep(step);
        gaMDModule_->finalizeCurrentStep(step, 10.0 * step, 0.0);
        gaMDModule_->writeRestartState(step);
    }
    const auto previous   = directory / "gamd-restart-prev.dat";
    const auto current    = directory / "gamd-restart.dat";
    const auto checkpoint = TextReader::readFileToString(previous);
    ASSERT_NE(checkpoint.find("saved_step 1\n"), std::string::npos);
    EXPECT_NE(TextReader::readFileToString(current).find("saved_step 4\n"), std::string::npos);

    // 第 5 步的 GaMD 文件已替换，但 .cpt 尚未提交，必须能恢复第 1 步。
    gaMDModule_->setCheckpointingThisStep(true);
    gaMDModule_->prepareStep(5);
    gaMDModule_->finalizeCurrentStep(5, 50.0, 0.0);
    gaMDModule_->writeRestartState(5);
    EXPECT_EQ(TextReader::readFileToString(previous), checkpoint);
    gaMDModule_ = std::make_unique<GaMDMDModule>();
    EXPECT_EQ(gaMDModule_->prepareStep(1, false, true).bias.stage, GaMDStage::ConventionalStatistics);
    gaMDModule_->finalizeCurrentStep(1, 10.0, 0.0);
    gaMDModule_->prepareStep(2);
    gaMDModule_->finalizeCurrentStep(2, 20.0, 0.0);
    gaMDModule_->writeRestartState(2);
    EXPECT_EQ(TextReader::readFileToString(previous), checkpoint);
}

TEST_F(GaMDTest, IndependentModuleInstancesDoNotShareStepResults)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "ntcmdprep 0\n";
        output << "ntcmd 2\n";
        output << "ntebprep 0\n";
        output << "nteb 2\n";
        output << "ntave 2\n";
        output << "para_nst 0\n";
        output << "reweight_nst 1\n";
        output << "sigma0P 6.0\n";
    }

    GaMDMDModule secondModule;
    gaMDModule_->prepareStep(1);
    gaMDModule_->finalizeCurrentStep(1, 12.0, 3.0);
    secondModule.prepareStep(1);

    EXPECT_DOUBLE_EQ(12.0, gaMDModule_->stepResult().potentialEnergy);
    EXPECT_DOUBLE_EQ(0.0, secondModule.stepResult().potentialEnergy);
    EXPECT_DOUBLE_EQ(1.0, secondModule.stepResult().scaleP);
}

TEST_F(GaMDTest, ResidentProductionEnergyStagesOnlyForHostConsumers)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "ntcmdprep 0\n";
        output << "ntcmd 2\n";
        output << "ntebprep 0\n";
        output << "nteb 2\n";
        output << "ntave 2\n";
        output << "para_nst 50\n";
        output << "reweight_nst 50\n";
        output << "sigma0P 6.0\n";
    }

    gaMDModule_->setCheckpointingThisStep(false);
    // 先实际完成统计，再测试生产阶段的调度。
    for (int step = 1; step <= 4; ++step)
    {
        gaMDModule_->prepareStep(step);
        EXPECT_TRUE(gaMDModule_->requiresHostEnergyThisStep(step));
        gaMDModule_->finalizeCurrentStep(step, 10.0 * step, 0.0);
    }

    gaMDModule_->prepareStep(49);
    EXPECT_FALSE(gaMDModule_->requiresHostEnergyThisStep(49));

    // 输出节奏本身不要求暂存：只有 resident 路径查询这个结果，而它总是缓冲生产文本输出。
    gaMDModule_->prepareStep(50);
    EXPECT_FALSE(gaMDModule_->requiresHostEnergyThisStep(50));

    // 与 md.cpp 相同的顺序：先记录检查点决定，再准备这一步。
    gaMDModule_->setCheckpointingThisStep(true);
    gaMDModule_->prepareStep(51);
    EXPECT_TRUE(gaMDModule_->requiresHostEnergyThisStep(51));
    gaMDModule_->setCheckpointingThisStep(false);
}

TEST_F(GaMDTest, BufferedProductionOutputDefersTextCadenceButNotCheckpointing)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    gmxUnsetenv("GMX_GAMD_FORCE_OVERRIDE_SCALEP");
    writeGaMDProductionInput(c_validGaMDRestart);
    gaMDModule_->setBufferedProductionOutputEnabled(true);
    gaMDModule_->prepareStep(50);
    EXPECT_TRUE(gaMDModule_->bufferedProductionOutputEnabled());
    EXPECT_FALSE(gaMDModule_->requiresHostEnergyThisStep(50));

    gaMDModule_->setCheckpointingThisStep(true);
    gaMDModule_->prepareStep(51);
    EXPECT_TRUE(gaMDModule_->requiresHostEnergyThisStep(51));
    gaMDModule_->setCheckpointingThisStep(false);
    gaMDModule_->setBufferedProductionOutputEnabled(false);
}

TEST_F(GaMDTest, GaMDCpuUpdateSelectsCpuReference)
{
    // 压力耦合、力输出、DD 原子排序和温度组数只限制 GPU 路径，不影响 CPU 更新。
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    inputrec.nstfout                      = 1;
    inputrec.pressureCouplingOptions.epc  = PressureCoupling::ParrinelloRahman;
    inputrec.pressureCouplingOptions.epct = PressureCouplingType::Anisotropic;
    setTemperatureCouplingGroupCount(&inputrec, 3);
    GaMDRuntimeChoices choices;
    choices.useGpuNonbonded    = false;
    choices.useGpuPme          = false;
    choices.useGpuBonded       = false;
    choices.useGpuUpdate       = false;
    choices.haveDDAtomOrdering = true;

    EXPECT_EQ(GaMDExecutionMode::CpuReference, selectExecutionMode(inputrec, choices));
}

TEST_F(GaMDTest, CpuGaMDRejectsDomainDecompositionAndMts)
{
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    GaMDRuntimeChoices choices;
    choices.useGpuUpdate              = false;
    choices.havePpDomainDecomposition = true;
    EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);

    choices.havePpDomainDecomposition = false;
    inputrec.useMts                   = true;
    EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);
}

TEST_F(GaMDTest, GaMDRejectsIntegratorsOtherThanMd)
{
    // 下面三类输入在 CPU 和 GPU 更新路径上都会被拒绝；用 CPU 更新测试，非 CUDA 构建也能运行。
    for (const auto integrator :
         { IntegrationAlgorithm::Steep, IntegrationAlgorithm::SD1, IntegrationAlgorithm::VV })
    {
        t_inputrec inputrec;
        setSupportedGaMDInput(&inputrec);
        inputrec.eI = integrator;
        GaMDRuntimeChoices choices;
        choices.useGpuUpdate = false;
        EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);
    }
}

TEST_F(GaMDTest, OnlyGaMDRejectsFreeEnergyPerturbation)
{
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    inputrec.efep = FreeEnergyPerturbationType::Yes;
    GaMDRuntimeChoices choices;
    for (bool gpuUpdate : { false, true })
    {
        choices.useGpuUpdate = gpuUpdate;
        EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);
    }
    inputrec.bDoGaMD = false;
    EXPECT_EQ(GaMDExecutionMode::Disabled, selectExecutionMode(inputrec, choices));
}

TEST(GaMDExecutionTest, OnlyGaMDRejectsReplicaExchange)
{
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    GaMDRuntimeChoices choices;
    choices.useReplicaExchange = true;
    EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);
    choices.useGpuUpdate = false;
    EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);
    inputrec.bDoGaMD = false;
    EXPECT_EQ(selectExecutionMode(inputrec, choices), GaMDExecutionMode::Disabled);
}

TEST_F(GaMDTest, GaMDRejectsRerun)
{
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    GaMDRuntimeChoices choices;
    choices.useGpuUpdate = false;
    choices.doRerun      = true;
    EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);
}

TEST_F(GaMDTest, GaMDRequiresEnergiesEveryStep)
{
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    inputrec.nstcalcenergy = 10;
    GaMDRuntimeChoices choices;
    choices.useGpuUpdate = false;
    EXPECT_THROW_GMX(selectExecutionMode(inputrec, choices), InconsistentInputError);
}

TEST_F(GaMDTest, NonGaMDSelectsDisabledAndIgnoresGaMDLimits)
{
    // TPR 没有 gamd 开关时选择 Disabled，GaMD 的限制不能拒绝任何输入；nstcalcenergy 保持默认值 0。
    t_inputrec inputrec;
    inputrec.nstfout                      = 1;
    inputrec.useMts                       = true;
    inputrec.pressureCouplingOptions.epc  = PressureCoupling::ParrinelloRahman;
    inputrec.pressureCouplingOptions.epct = PressureCouplingType::Anisotropic;
    GaMDRuntimeChoices choices;
    choices.useGpuNonbonded           = false;
    choices.useGpuPme                 = false;
    choices.useGpuBonded              = false;
    choices.havePpDomainDecomposition = true;
    choices.haveDDAtomOrdering        = true;
    choices.haveSeparatePmeRank       = true;
    choices.doRerun                   = true;

    EXPECT_EQ(GaMDExecutionMode::Disabled, selectExecutionMode(inputrec, choices));
    EXPECT_STREQ("disabled", gaMDExecutionModeName(GaMDExecutionMode::Disabled));
}

#if GMX_GPU_CUDA
TEST_F(GaMDTest, GaMDGpuExecutionModeSelectsResidentPathAutomatically)
{
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    setTemperatureCouplingGroupCount(&inputrec, 2);
    EXPECT_EQ(GaMDExecutionMode::GpuResident, selectExecutionMode(inputrec, GaMDRuntimeChoices()));
    EXPECT_STREQ("GPU resident", gaMDExecutionModeName(GaMDExecutionMode::GpuResident));
}

TEST_F(GaMDTest, GaMDGpuExecutionModeRejectsUnsupportedWorkloads)
{
    // 每个块都在受支持的组合上只改一项。
    t_inputrec supportedInput;
    setSupportedGaMDInput(&supportedInput);
    {
        GaMDRuntimeChoices choices;
        choices.useGpuNonbonded = false;
        EXPECT_THROW_GMX(selectExecutionMode(supportedInput, choices), InconsistentInputError);
    }
    {
        GaMDRuntimeChoices choices;
        choices.useGpuPme = false;
        EXPECT_THROW_GMX(selectExecutionMode(supportedInput, choices), InconsistentInputError);
    }
    {
        GaMDRuntimeChoices choices;
        choices.useGpuBonded = false;
        EXPECT_THROW_GMX(selectExecutionMode(supportedInput, choices), InconsistentInputError);
    }
    {
        GaMDRuntimeChoices choices;
        choices.havePpDomainDecomposition = true;
        EXPECT_THROW_GMX(selectExecutionMode(supportedInput, choices), InconsistentInputError);
    }
    {
        GaMDRuntimeChoices choices;
        choices.haveSeparatePmeRank = true;
        EXPECT_THROW_GMX(selectExecutionMode(supportedInput, choices), InconsistentInputError);
    }
    {
        GaMDRuntimeChoices choices;
        choices.haveDDAtomOrdering = true;
        EXPECT_THROW_GMX(selectExecutionMode(supportedInput, choices), InconsistentInputError);
    }
    {
        t_inputrec inputrec;
        setSupportedGaMDInput(&inputrec);
        inputrec.pressureCouplingOptions.epc = PressureCoupling::ParrinelloRahman;
        EXPECT_THROW_GMX(selectExecutionMode(inputrec, GaMDRuntimeChoices()), InconsistentInputError);
    }
    {
        t_inputrec inputrec;
        setSupportedGaMDInput(&inputrec);
        inputrec.pressureCouplingOptions.epc  = PressureCoupling::CRescale;
        inputrec.pressureCouplingOptions.epct = PressureCouplingType::Anisotropic;
        EXPECT_THROW_GMX(selectExecutionMode(inputrec, GaMDRuntimeChoices()), InconsistentInputError);
    }
    {
        t_inputrec inputrec;
        setSupportedGaMDInput(&inputrec);
        inputrec.nstfout = 10;
        EXPECT_THROW_GMX(selectExecutionMode(inputrec, GaMDRuntimeChoices()), InconsistentInputError);
    }
    {
        t_inputrec inputrec;
        setSupportedGaMDInput(&inputrec);
        setTemperatureCouplingGroupCount(&inputrec, 3);
        EXPECT_THROW_GMX(selectExecutionMode(inputrec, GaMDRuntimeChoices()), InconsistentInputError);
    }
}

TEST_F(GaMDTest, GaMDGpuExecutionModeAcceptsSupportedCRescaleTypes)
{
    for (const auto type : { PressureCouplingType::Isotropic, PressureCouplingType::SemiIsotropic })
    {
        t_inputrec inputrec;
        setSupportedGaMDInput(&inputrec);
        inputrec.pressureCouplingOptions.epc  = PressureCoupling::CRescale;
        inputrec.pressureCouplingOptions.epct = type;
        EXPECT_EQ(GaMDExecutionMode::GpuResident, selectExecutionMode(inputrec, GaMDRuntimeChoices()));
    }
}
#else
TEST_F(GaMDTest, GaMDGpuExecutionModeRejectsNonCudaBuild)
{
    t_inputrec inputrec;
    setSupportedGaMDInput(&inputrec);
    EXPECT_THROW_GMX(selectExecutionMode(inputrec, GaMDRuntimeChoices()), InconsistentInputError);
}
#endif

TEST_F(GaMDTest, IrestProductionCheckpointCanContinueWithoutDuplicateRows)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "ntcmdprep 0\n";
        output << "ntcmd 2\n";
        output << "ntebprep 0\n";
        output << "nteb 2\n";
        output << "ntave 2\n";
        output << "para_nst 1\n";
        output << "reweight_nst 1\n";
        output << "sigma0P 6.0\n";
    }

    // 和实际 MD 循环一样，先决定是否写检查点，再求力、结算并保存。
    const std::array<double, 4> energies = { 0.0, 10.0, 0.0, 30.0 };
    for (int step = 1; step <= 4; step++)
    {
        gaMDModule_->setCheckpointingThisStep(step == 4);
        gaMDModule_->prepareStep(step);
        gaMDModule_->finalizeCurrentStep(step, energies[step - 1], 0.0);
        gaMDModule_->writeRestartState(step);
    }
    const auto trained = gaMDModule_->prepareStep(5).bias;
    ASSERT_DOUBLE_EQ(trained.thresholdP, 30.0);

    gaMDModule_ = std::make_unique<GaMDMDModule>();
    std::filesystem::remove("gamd-para.dat");
    std::filesystem::remove("gamd-reweight.dat");
    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "irest_gamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "para_nst 1\n";
        output << "reweight_nst 1\n";
        output << "sigma0P 6.0\n";
    }

    const auto production = gaMDModule_->prepareStep(0).bias;
    EXPECT_DOUBLE_EQ(production.thresholdP, trained.thresholdP);
    EXPECT_DOUBLE_EQ(production.kP, trained.kP);
    gaMDModule_->finalizeCurrentStep(0, 15.0, 0.0);
    gaMDModule_->setCheckpointingThisStep(true);
    gaMDModule_->prepareStep(1);
    gaMDModule_->finalizeCurrentStep(1, 15.0, 0.0);
    gaMDModule_->writeRestartState(1);
    gaMDModule_->setCheckpointingThisStep(false);

    const Index paraRowsAtCheckpoint     = countNumericRows("gamd-para.dat");
    const Index reweightRowsAtCheckpoint = countNumericRows("gamd-reweight.dat");
    ASSERT_EQ(paraRowsAtCheckpoint, 1U);
    ASSERT_EQ(reweightRowsAtCheckpoint, 1U);

    gaMDModule_ = std::make_unique<GaMDMDModule>();
    // 模拟旧版只写完一个文件的中断，已有完整行要保留，残缺的另一个文件要补行。
    {
        std::ofstream truncated("gamd-reweight.dat");
        truncated << "# reweight\n1 1 partial\n";
    }
    gaMDModule_->prepareStep(1, false, true);
    gaMDModule_->finalizeCurrentStep(1, 15.0, 0.0);

    EXPECT_EQ(countNumericRows("gamd-para.dat"), paraRowsAtCheckpoint);
    EXPECT_EQ(countNumericRows("gamd-reweight.dat"), reweightRowsAtCheckpoint);
}

TEST_F(GaMDTest, RestartRenameFailurePreservesTheCurrentSnapshot)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    writeGaMDProductionInput(c_validGaMDRestart);

    GaMDDiagnostics diagnostics;
    GaMDRuntime     runtime(diagnostics);
    runtime.prepareStep(0, false);
    runtime.setCheckpointingThisStep(true);

    // 用非空目录阻止备份轮转，确认重命名失败不会丢掉原重启文件。
    std::filesystem::create_directory("gamd-restart-prev.dat");
    const std::filesystem::path restartPath          = "gamd-restart.dat";
    const std::filesystem::path temporaryRestartPath = "gamd-restart.dat.tmp";
    const std::filesystem::path markerPath           = "gamd-restart-prev.dat/marker";
    {
        std::ofstream marker(markerPath);
        marker << "preserve\n";
    }

    EXPECT_THROW_GMX(runtime.writeRestartState(0), FileIOError);
    EXPECT_EQ(TextReader::readFileToString(restartPath), c_validGaMDRestart);
    EXPECT_EQ(TextReader::readFileToString(markerPath), "preserve\n");
    EXPECT_NE(TextReader::readFileToString(temporaryRestartPath).find("saved_step 0\n"), std::string::npos);
}

TEST_F(GaMDTest, RestartReconciliationPreservesOriginalAfterWriteFailure)
{
#if defined(__linux__) && GTEST_HAS_DEATH_TEST
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    std::string            restart = c_validGaMDRestart;
    restart.replace(
            restart.find("saved_step 10"), std::string("saved_step 10").size(), "saved_step 65");
    writeGaMDProductionInput(restart);

    // 每行固定为 128 字节，让写入在刷新之前就触发文件大小限制。
    std::string originalOutput;
    for (int step = 1; step <= 65; ++step)
    {
        std::string row = "1 " + std::to_string(step) + " 0 0 1 1 1 0 0";
        row.resize(127, ' ');
        originalOutput += row + '\n';
    }
    const std::filesystem::path reweightPath = "gamd-reweight.dat";
    {
        std::ofstream output(reweightPath);
        output << originalOutput;
    }

    // 限制只作用于 death test 子进程，不改变其余测试的文件写入。
    const struct rlimit fileSizeLimit = { 4096, 4096 };
    GMX_EXPECT_DEATH_IF_SUPPORTED(
            {
                std::signal(SIGXFSZ, SIG_IGN);
                GMX_RELEASE_ASSERT(setrlimit(RLIMIT_FSIZE, &fileSizeLimit) == 0,
                                   "Could not configure the test file-size limit");
                gaMDModule_->prepareStep(65, false, true);
            },
            "Failed to flush and synchronize GaMD file");
    EXPECT_EQ(TextReader::readFileToString(reweightPath), originalOutput);
#else
    GTEST_SKIP() << "This test requires Linux file-size limits and death tests.";
#endif
}

TEST_F(GaMDTest, RestartRejectsMalformedRecordsBeforeRestoringState)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory           workingDirectory(directory);
    const std::array<std::string, 4> suffixes{ "saved_step 10\n",
                                               "unexpected 1\n",
                                               "statP 10 0 5 2 0 2 10 1 0.1\n",
                                               "version 3 trailing\n" };
    const std::array<const char*, 4> errors{ "Duplicate", "Unknown", "Duplicate", "Duplicate" };
    for (Index suffixIndex = 0; suffixIndex < ssize(suffixes); suffixIndex++)
    {
        writeGaMDProductionInput(c_validGaMDRestart + suffixes[suffixIndex]);
        GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), errors[suffixIndex]);
    }
    std::string trailing = c_validGaMDRestart;
    trailing.replace(
            trailing.find("version 3\n"), std::string("version 3\n").size(), "version 3 trailing\n");
    writeGaMDProductionInput(trailing);
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "Unexpected trailing token");

    std::string missingFlag = c_validGaMDRestart;
    missingFlag.erase(missingFlag.find("production_restart 1\n"),
                      std::string("production_restart 1\n").size());
    writeGaMDProductionInput(missingFlag);
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "requires production_restart");

    // 自适应快照必须带完整且有限的原始偏置；老版本不接受新增字段。
    std::string missingBias = c_validGaMDRestart;
    missingBias.replace(0, std::string("version 3").size(), "version 4");
    writeGaMDProductionInput(missingBias);
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "replay_bias");
    writeGaMDProductionInput(missingBias + "replay_bias 1 -1 0 0\n");
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "replay_bias");
    writeGaMDProductionInput(c_validGaMDRestart + "replay_bias 1 0 0 0\n");
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "replay_bias");

    writeGaMDProductionInput(missingBias + "replay_bias 1 0 0 0\n");
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "replay_bias");

    std::string invalidFlag = c_validGaMDRestart;
    invalidFlag.replace(invalidFlag.find("production_restart 1"),
                        std::string("production_restart 1").size(),
                        "production_restart 2");
    writeGaMDProductionInput(invalidFlag);
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "production_restart must be 0 or 1");
}

TEST_F(GaMDTest, RestartReadsAllSupportedVersions)
{
    TestFileManager fileManager;
    for (int version = 1; version <= 3; version++)
    {
        const auto directory = fileManager.getOutputTempDirectory()
                               / TestFileManager::getTestSpecificFileNameRoot() / std::to_string(version);
        ScopedWorkingDirectory workingDirectory(directory);
        std::string            restart = productionRestartWithInterval(4);
        restart.replace(restart.find("version 3"),
                        std::string("version 3").size(),
                        "version " + std::to_string(version));
        if (version < 3)
        {
            restart.erase(restart.find("production_restart 1\n"),
                          std::string("production_restart 1\n").size());
        }
        if (version == 1)
        {
            restart.erase(restart.find("windowP 0 0 0\n"), std::string("windowP 0 0 0\n").size());
            restart.erase(restart.find("windowD 0 0 0\n"), std::string("windowD 0 0 0\n").size());
        }
        writeGaMDProductionInput(restart);
        gaMDModule_              = std::make_unique<GaMDMDModule>();
        const GaMDStepPlan& plan = gaMDModule_->prepareStep(0);
        EXPECT_EQ(plan.bias.stage, GaMDStage::Production);
        EXPECT_DOUBLE_EQ(plan.bias.thresholdP, 10.0);

        // 旧版快照虽没有生产标志，续跑时也要提醒缺失的生产权重。
        LoggerTestHelper log;
        log.expectEntryMatchingRegex(MDLogger::LogLevel::Warning, "step 8.*is none");
        GaMDDiagnostics diagnostics;
        diagnostics.setLogger(log.logger());
        GaMDRuntime resumed(diagnostics);
        resumed.prepareStep(10, false, true);
    }
}

TEST_F(GaMDTest, RestartSelectsOnlyAValidatedMatchingSnapshot)
{
    TestFileManager fileManager;
    const auto      directory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory workingDirectory(directory);
    writeGaMDProductionInput(c_validGaMDRestart + "saved_step 10\n");
    {
        std::ofstream previous("gamd-restart-prev.dat");
        previous << c_validGaMDRestart;
    }
    const GaMDStepPlan& recovered = gaMDModule_->prepareStep(10, false, true);
    EXPECT_EQ(recovered.bias.stage, GaMDStage::Production);
    EXPECT_DOUBLE_EQ(recovered.bias.thresholdP, 10.0);

    // 当前快照有效且匹配时，无关的旧备份不能阻止正常续跑。
    gaMDModule_ = std::make_unique<GaMDMDModule>();
    writeGaMDProductionInput(c_validGaMDRestart);
    {
        std::ofstream previous("gamd-restart-prev.dat");
        previous << "corrupted backup\n";
    }
    EXPECT_EQ(gaMDModule_->prepareStep(10, false, true).bias.stage, GaMDStage::Production);
}

TEST_F(GaMDTest, RestartRetains64BitCounters)
{
    TestFileManager fileManager;
    const auto      workDirectory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDirectory);
    {
        std::ofstream input("gamd.in");
        input << "igamd 1\nirest_gamd 1\niE 1\niEP 1\nreweight_nst 50\nsigma0P 6.0\n";
        std::ofstream restart("gamd-restart.dat");
        restart << "version 3\nsaved_step 5000000000\nproduction_restart 1\n";
        restart << "params 1 1 1 1 10 20 10 20 10 50 25.104 25.104\n";
        restart << "windowP 4000000000 5 2\nwindowD 0 0 0\n";
        restart << "statP 10 0 5 2 0 4000000000 10 1 0.1\n";
        restart << "statD -1e99 1e99 0 0.001 0 0 0 0 0\n";
    }

    // 超过 32 位的步数和窗口计数必须完整地读回并再次写出。
    gaMDModule_->prepareStep(INT64_C(5000000000));
    gaMDModule_->setCheckpointingThisStep(true);
    gaMDModule_->writeRestartState(INT64_C(5000000000));

    int64_t       restoredStep        = -1;
    int64_t       restoredWindowCount = -1;
    std::ifstream restart("gamd-restart.dat");
    std::string   line;
    while (std::getline(restart, line))
    {
        std::istringstream columns(line);
        std::string        key;
        columns >> key;
        if (key == "saved_step")
        {
            columns >> restoredStep;
        }
        else if (key == "windowP")
        {
            columns >> restoredWindowCount;
        }
    }
    EXPECT_EQ(restoredStep, INT64_C(5000000000));
    EXPECT_EQ(restoredWindowCount, INT64_C(4000000000));
}

TEST_F(GaMDTest, StrictInputRejectsMissingAndTrailingValues)
{
    TestFileManager fileManager;
    const auto      workDirectory =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDirectory);
    {
        std::ofstream input("gamd.in");
        input << "igamd\n";
    }
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "Missing or invalid value");
    {
        std::ofstream input("gamd.in");
        input << "igamd 1 unexpected\n";
    }
    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "Unexpected trailing token");
}

TEST_F(GaMDTest, StrictInputRejectsUnknownParameter)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "ntcmdprep 0\n";
        output << "ntcmd 2\n";
        output << "ntebprep 0\n";
        output << "nteb 2\n";
        output << "ntave 2\n";
        output << "reweight_nst 1\n";
        output << "sigma0P 6.0\n";
        output << "misspelled_parameter 7\n";
    }

    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "Unknown GaMD parameter");
}

TEST_F(GaMDTest, StrictInputRejectsDuplicateParameter)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "igamd 3\n";
    }

    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "Duplicate GaMD parameter");
}

TEST_F(GaMDTest, StrictInputRejectsInvalidRange)
{
    TestFileManager fileManager;
    const auto      workDir =
            fileManager.getOutputTempDirectory() / TestFileManager::getTestSpecificFileNameRoot();
    ScopedWorkingDirectory scopedWorkingDirectory(workDir);

    {
        std::ofstream output("gamd.in");
        output << "igamd 1\n";
        output << "iE 1\n";
        output << "iEP 1\n";
        output << "ntcmdprep 0\n";
        output << "ntcmd 2\n";
        output << "ntebprep 0\n";
        output << "nteb 2\n";
        output << "ntave 2\n";
        output << "reweight_nst 0\n";
        output << "sigma0P 6.0\n";
    }

    GMX_EXPECT_DEATH_IF_SUPPORTED(gaMDModule_->prepareStep(0), "reweight_nst must be positive");
}

} // namespace
} // namespace test
} // namespace gmx

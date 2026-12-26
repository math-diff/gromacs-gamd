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
 * \brief Reads and writes the compatible GaMD restart and text protocols.
 *
 * \ingroup module_applied_forces
 */
#include "gmxpre.h"

#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdio>

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "gromacs/math/units.h"
#include "gromacs/math/utilities.h"
#include "gromacs/utility/exceptions.h"
#include "gromacs/utility/futil.h"
#include "gromacs/utility/path.h"
#include "gromacs/utility/strconvert.h"
#include "gromacs/utility/stringutil.h"
#include "gromacs/utility/textreader.h"

#include "gamddiagnostics.h"
#include "gamdruntime.h"

//! \cond internal
namespace gmx
{
namespace
{

/*! \internal \brief Tests accessibility using the legacy not-found policy. */
bool fileExists(const char* filename)
{
    return File::exists(filename, File::returnFalseOnError);
}

/*! \internal \brief Checks all stream errors before synchronizing a GaMD output file. */
void flushAndSyncGaMDFile(FILE* fp, const char* filename)
{
    if (fp == nullptr)
    {
        return;
    }
    // 刷新成功也不能抹去此前的写入失败，否则会提交不完整的重整文件。
    if (std::fflush(fp) != 0 || std::ferror(fp) != 0 || gmx_fsync(fp) != 0)
    {
        GMX_THROW(FileIOError(formatString("Failed to flush and synchronize GaMD file '%s'.", filename)));
    }
}

//! Header of a new gamd-reweight.dat.
const char* const c_reweightFileHeader =
        "# GaMD reweighting file\n"
        "# Energies in kcal/mol; bias applied at this step (stages 3-5). For fixed-bias analysis "
        "use stage 5 only.\n"
        "# reweight_nst,total_nstep,Unboosted-Potential-Energy,"
        "Unboosted-Dihedral-Energy,Total-Force-Weight,Dihedral-Force-Weight,"
        "Effective-Dihedral-Force-Weight,Boost-Energy-Potential,"
        "Boost-Energy-Dihedral\n";

//! Header of a new gamd-para.dat.
const char* const c_parameterFileHeader =
        "# GaMD parameter history\n"
        "# Energies in kJ/mol; k0 is dimensionless; k in (kJ/mol)^-1. Parameters after this step's "
        "statistics update.\n"
        "# para_nst,total_nstep,stage,"
        "VmaxP,VminP,VavgP,SigmaVP,EP,k0P,kP,"
        "VmaxD,VminD,VavgD,SigmaVD,ED,k0D,kD\n";

/*! \internal \brief Opens a legacy text output on first use and returns the borrowed handle.
 *
 * Continuations append to the existing file; a new or empty file starts with its header.
 */
FILE* openGaMDTextOutput(FilePtr* file, const char* filename, const char* header)
{
    if (*file != nullptr)
    {
        return file->get();
    }

    file->reset(std::fopen(filename, "a"));
    if (*file == nullptr)
    {
        GMX_THROW(FileIOError(formatString("Failed to open %s for writing.", filename)));
    }
    // 刚建好文件就被强杀时会留下空文件，续跑时也要补上表头。
    if (std::fseek(file->get(), 0, SEEK_END) == 0 && std::ftell(file->get()) == 0)
    {
        std::fprintf(file->get(), "%s", header);
        flushAndSyncGaMDFile(file->get(), filename);
    }
    return file->get();
}

//! 只有参数表会给未启用的偏置分量写入 NaN。
constexpr int c_parameterColumns = 17;

//! Optional output history. A v1-v4 reader that predates this hint sees a comment.
constexpr char c_reweightBeforeTag[] = "# reweight_before_saved_step ";

/*! \internal \brief Validates a complete legacy output row, including NaN placeholders. */
bool parseGaMDTextRow(const std::string& line, int expectedColumns, int boostType, int64_t* step)
{
    const std::vector<std::string> tokens = splitString(line);
    // 只有步号紧接文件末尾时才可能只写了一半。空格、制表符或换行都能确定步号。
    if (tokens.size() < 2
        || (tokens.size() == 2 && !std::isspace(static_cast<unsigned char>(line.back()))))
    {
        return false;
    }

    try
    {
        // 即使后面的列丢失，也要先弄清这是过去的样本还是可以重算的本步。
        *step = int64FromString(tokens[1].c_str());
        // 即使末列仍能解析，缺少换行的数值也可能已经截断。
        if (line.back() != '\n' || static_cast<int>(tokens.size()) != expectedColumns)
        {
            return false;
        }
        for (int column = 0; column < expectedColumns; ++column)
        {
            const double value = doubleFromString(tokens[column].c_str());
            if (std::isfinite(value))
            {
                continue;
            }

            // 参数表前三列是间隔、步号和阶段，之后依次是总势能和二面角各七列。
            if (expectedColumns != c_parameterColumns || !std::isnan(value))
            {
                return false;
            }
            const bool unusedPotential = column >= 3 && column < 10 && !gaMDUsesPotentialBoost(boostType);
            const bool unusedDihedral = column >= 10 && !gaMDUsesDihedralBoost(boostType);
            if (!unusedPotential && !unusedDihedral)
            {
                return false;
            }
        }
    }
    catch (const InvalidInputError&)
    {
        return false;
    }

    return true;
}

/* The GROMACS checkpoint and these human-readable files cannot be committed as
 * one filesystem transaction.  Make continuation deterministic instead: the
 * restart file is the commit record, and on load each text file is atomically
 * rebuilt to contain exactly one complete row per step through savedStep.
 * Re-running this repair after another interruption is safe and idempotent. */
/*! \internal \brief Atomically retains complete unique output rows through the checkpoint step.
 *
 * \returns the retained rows so the caller can check a particular step without rereading the file.
 */
std::map<int64_t, std::string> reconcileGaMDTextFile(const char*     filename,
                                                     int             expectedColumns,
                                                     int             boostType,
                                                     int64_t         savedStep,
                                                     int64_t         replayStep,
                                                     const MDLogger& logger)
{
    if (!fileExists(filename))
    {
        return {};
    }

    TextReader input(filename);

    std::vector<std::string>       headers;
    std::set<std::string>          seenHeaders;
    std::map<int64_t, std::string> rowsByStep;
    std::set<int64_t>              incompletePastSteps;
    int64_t                        malformedRows = 0;
    int64_t                        futureRows    = 0;
    int64_t                        duplicateRows = 0;
    std::string                    line;
    while (input.readLine(&line))
    {
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
        {
            continue;
        }
        if (line[first] == '#' || line[first] == ';')
        {
            if (line.back() == '\n')
            {
                line.pop_back();
            }
            if (seenHeaders.insert(line).second)
            {
                headers.push_back(line);
            }
            continue;
        }

        int64_t rowStep = -1;
        if (!parseGaMDTextRow(line, expectedColumns, boostType, &rowStep))
        {
            if (rowStep >= 0 && rowStep < replayStep)
            {
                incompletePastSteps.insert(rowStep);
            }
            malformedRows++;
            continue;
        }
        if (rowStep > savedStep)
        {
            futureRows++;
            continue;
        }
        if (!rowsByStep.emplace(rowStep, line).second)
        {
            duplicateRows++;
        }
    }
    input.close();

    // 完整副本也可能在残行后面。读完后仍缺少旧样本，就保留原文件并要求恢复。
    for (const int64_t pastStep : incompletePastSteps)
    {
        if (rowsByStep.count(pastStep) == 0)
        {
            GMX_THROW(InconsistentInputError(
                    formatString("Incomplete GaMD row in %s at step %" PRId64
                                 " predates checkpoint step %" PRId64
                                 ". Restore the intact file before continuing.",
                                 filename,
                                 pastStep,
                                 replayStep)));
        }
    }

    const std::string tmpName = std::string(filename) + ".reconcile.tmp";
    FilePtr           outputFile(std::fopen(tmpName.c_str(), "w"));
    FILE*             fp = outputFile.get();
    if (fp == nullptr)
    {
        GMX_THROW(FileIOError(
                formatString("Failed to open '%s' for continuation repair.", tmpName.c_str())));
    }
    for (const std::string& header : headers)
    {
        std::fprintf(fp, "%s\n", header.c_str());
    }
    for (const auto& row : rowsByStep)
    {
        std::fputs(row.second.c_str(), fp);
    }
    flushAndSyncGaMDFile(fp, tmpName.c_str());
    if (std::fclose(outputFile.release()) != 0)
    {
        GMX_THROW(FileIOError(
                formatString("Failed to close repaired GaMD text file '%s'.", tmpName.c_str())));
    }
    gmx_file_rename(tmpName, filename);

    if (malformedRows > 0 || futureRows > 0 || duplicateRows > 0)
    {
        GMX_LOG(logger.warning)
                .asParagraph()
                .appendTextFormatted("[GaMD WARNING] Repaired %s at checkpoint step %" PRId64
                                     ": removed %" PRId64
                                     " "
                                     "malformed/partial, %" PRId64 " post-checkpoint, and %" PRId64
                                     " duplicate rows.\n",
                                     filename,
                                     replayStep,
                                     malformedRows,
                                     futureRows,
                                     duplicateRows);
    }
    return rowsByStep;
}

/*! \internal \brief Writes all persisted statistics in the legacy column order. */
void writeStatsLine(FILE* fp, const char* name, const GaMDEnergyStatistics& s)
{
    std::fprintf(fp,
                 "%s %.17g %.17g %.17g %.17g %.17g %" PRId64 " %.17g %.17g %.17g\n",
                 name,
                 s.maximum,
                 s.minimum,
                 s.average,
                 s.deviation,
                 s.m2,
                 s.count,
                 s.threshold,
                 s.k0,
                 s.forceConstant);
}

/*! \internal \brief Converts the nine statistics fields of a size-checked restart row. */
GaMDEnergyStatistics readStatsLine(ArrayRef<const std::string> columns)
{
    // 各版本的统计列顺序相同，转换失败由候选快照解析器统一报告。
    return { doubleFromString(columns[1].c_str()), doubleFromString(columns[2].c_str()),
             doubleFromString(columns[3].c_str()), doubleFromString(columns[4].c_str()),
             doubleFromString(columns[5].c_str()), int64FromString(columns[6].c_str()),
             doubleFromString(columns[7].c_str()), doubleFromString(columns[8].c_str()),
             doubleFromString(columns[9].c_str()) };
}

/*! \internal \brief Writes the active population-statistics window. */
void writeWindowStatsLine(FILE* fp, const char* name, const GaMDWindowStatistics& s)
{
    std::fprintf(fp, "%s %" PRId64 " %.17g %.17g\n", name, s.count, s.mean, s.m2);
}

/*! \internal \brief Converts the three window fields of a size-checked restart row. */
GaMDWindowStatistics readWindowStatsLine(ArrayRef<const std::string> columns)
{
    return { int64FromString(columns[1].c_str()),
             doubleFromString(columns[2].c_str()),
             doubleFromString(columns[3].c_str()) };
}

} // namespace

void GaMDRuntime::writeRestartState(int64_t step)
{
    // 两个训练边界即使不写 .cpt，也要交付本步刚算完的参数。
    const bool stageBoundary = parameters_.restartMode == 0
                               && (step == parameters_.conventionalEnd
                                   || step == parameters_.conventionalEnd + parameters_.boostLength);
    if (!parametersLoaded_ || step < 0 || (!checkpointingThisStep_ && !stageBoundary))
    {
        return;
    }

    const bool adaptive = gaMDUpdatesStatistics(stepPlan_.bias.stage);
    GMX_RELEASE_ASSERT(!adaptive || lastAccountedStep_ == step,
                       "Save adaptive GaMD statistics only after accounting for this step");

    const char* tmpName      = "gamd-restart.dat.tmp";
    const char* finalName    = "gamd-restart.dat";
    const char* previousName = "gamd-restart-prev.dat";

    // Rows already emitted before this checkpoint must reach durable storage
    // before the restart state is used as their commit record.
    flushAndSyncGaMDFile(reweightFile_.get(), "gamd-reweight.dat");
    flushAndSyncGaMDFile(parameterFile_.get(), "gamd-para.dat");

    FilePtr outputFile(std::fopen(tmpName, "w"));
    FILE*   fp = outputFile.get();
    if (fp == nullptr)
    {
        GMX_THROW(FileIOError(formatString("Failed to open %s for writing GaMD restart state.", tmpName)));
    }

    std::fprintf(fp, "# GaMD restart state\n");
    // 生产阶段和准备阶段没有统计更新，保留原有 v3 格式。
    if (adaptive)
    {
        const auto& bias = stepPlan_.bias;
        std::fprintf(fp, "version 4\n");
        std::fprintf(
                fp, "replay_bias %.17g %.17g %.17g %.17g\n", bias.thresholdP, bias.kP, bias.thresholdD, bias.kD);
    }
    else
    {
        std::fprintf(fp, "version 3\n");
    }
    std::fprintf(fp, "saved_step %" PRId64 "\n", step);
    std::fprintf(fp, "production_restart %d\n", parameters_.restartMode);
    // 转生产时本步记录可以被替换，甚至不再输出。只承诺保存步之前的实写行。
    const int64_t lastBefore = lastReweightStep_ < step ? lastReweightStep_ : previousReweightStep_;
    std::fprintf(fp, "%s%" PRId64 "\n", c_reweightBeforeTag, lastBefore);

    // 参数也写出，续跑时做一致性检查
    std::fprintf(fp,
                 "params %d %d %d %d %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64
                 " %" PRId64 " %.17g %.17g\n",
                 parameters_.boostType,
                 parameters_.thresholdMode,
                 parameters_.potentialMode,
                 parameters_.dihedralMode,
                 parameters_.conventionalPrepEnd,
                 parameters_.conventionalEnd,
                 parameters_.boostPrepLength,
                 parameters_.boostLength,
                 parameters_.averagingWindow,
                 parameters_.reweightInterval,
                 parameters_.potentialSigmaLimit,
                 parameters_.dihedralSigmaLimit);

    writeWindowStatsLine(fp, "windowP", potentialWindowStatistics_);
    writeWindowStatsLine(fp, "windowD", dihedralWindowStatistics_);
    writeStatsLine(fp, "statP", potentialStatistics_);
    writeStatsLine(fp, "statD", dihedralStatistics_);

    flushAndSyncGaMDFile(fp, tmpName);
    if (std::fclose(outputFile.release()) != 0)
    {
        GMX_THROW(FileIOError(formatString("Failed to close %s after writing GaMD restart state.", tmpName)));
    }

    // 阶段边界只更新训练结果，必须保留与磁盘上 .cpt 匹配的那一份。
    if (fileExists(finalName) && (!preservePreviousRestart_ || !fileExists(previousName)))
    {
        gmx_file_rename(finalName, previousName);
    }
    gmx_file_rename(tmpName, finalName);
    preservePreviousRestart_ = !checkpointingThisStep_;
}

namespace
{

// 重启数据必须先通过完整性检查，再交给算法状态。
/*! \internal \brief Checks finite values and invariants of persisted energy statistics. */
bool validStats(const GaMDEnergyStatistics& statistics)
{
    return std::isfinite(statistics.maximum) && std::isfinite(statistics.minimum)
           && std::isfinite(statistics.average) && std::isfinite(statistics.deviation)
           && std::isfinite(statistics.m2) && std::isfinite(statistics.threshold)
           && std::isfinite(statistics.k0) && std::isfinite(statistics.forceConstant)
           && statistics.count >= 0 && statistics.deviation >= 0.0 && statistics.m2 >= 0.0
           && statistics.k0 >= 0.0 && statistics.k0 <= 1.0 && statistics.forceConstant >= 0.0
           && (statistics.count == 0 || statistics.maximum >= statistics.minimum);
}

/*! \internal \brief Checks invariants of an incomplete Welford window. */
bool validWindowStats(const GaMDWindowStatistics& statistics)
{
    return statistics.count >= 0 && std::isfinite(statistics.mean) && std::isfinite(statistics.m2)
           && statistics.m2 >= 0.0;
}

//! 空窗或单个样本没有离差；窗口均值不可能超出所有已采样能量的范围。
bool consistentTrainingWindow(const GaMDWindowStatistics& window, const GaMDEnergyStatistics& statistics)
{
    return (window.count > 1 || window.m2 == 0)
           && (window.count == 0
               || (window.mean >= statistics.minimum && window.mean <= statistics.maximum));
}

//! 用训练时的同一套公式核对保存值。退化窗口会保留原参数，不能用新极值反推旧偏置。
bool consistentTrainedBias(const GaMDEnergyStatistics& statistics, int thresholdMode, double sigmaLimit)
{
    if (statistics.average < statistics.minimum || statistics.average > statistics.maximum)
    {
        return false;
    }
    auto expected = statistics;
    calculateThresholdAndForceConstant(thresholdMode, sigmaLimit, compat::make_not_null(&expected));
    constexpr double c_relativeTolerance = 1e-9;
    return gmx_within_tol(statistics.threshold, expected.threshold, c_relativeTolerance)
           && gmx_within_tol(statistics.k0, expected.k0, c_relativeTolerance)
           && gmx_within_tol(statistics.forceConstant, expected.forceConstant, c_relativeTolerance);
}

// 先形成完整、已验证的快照，再选择文件和更新运行状态。
/*! \internal \brief Complete candidate state validated before restoring a simulation. */
struct GaMDRestartState
{
    //! Parsed legacy restart version.
    int version = 0;
    //! Step associated with this checkpoint commit record.
    int64_t savedStep = -1;
    //! Whether the saved simulation forced production mode.
    bool productionRestart = false;
    //! Whether the input explicitly supplied the production-mode field.
    bool hasProductionRestart = false;
    //! Older snapshots do not carry the actual output history.
    std::optional<int64_t> reweightBeforeSavedStep;
    //! Bias in effect before the saved adaptive step updated the statistics.
    GaMDBiasParameters replayBias;
    //! Persisted physical and stage parameters.
    GaMDParameters parameters;
    //! Persisted potential-energy statistics.
    GaMDEnergyStatistics potentialStatistics;
    //! Persisted dihedral-energy statistics.
    GaMDEnergyStatistics dihedralStatistics;
    //! Incomplete potential-energy statistics window.
    GaMDWindowStatistics potentialWindow;
    //! Incomplete dihedral-energy statistics window.
    GaMDWindowStatistics dihedralWindow;
};

/*! \internal \brief Parses and validates a candidate snapshot without changing live state. */
std::optional<GaMDRestartState> readGaMDRestartState(const char*            filename,
                                                     std::optional<int64_t> adaptiveStep,
                                                     std::string*           error)
{
    error->clear();
    if (!fileExists(filename))
    {
        return std::nullopt;
    }
    GaMDRestartState      state;
    std::set<std::string> fields;
    std::string           line;
    int64_t               lineNumber = 0;
    try
    {
        TextReader input(filename);
        while (input.readLine(&line))
        {
            lineNumber++;
            // 这条注释只用于缺行提醒。损坏或重复时按旧快照处理，不影响偏置状态。
            if (startsWith(line, c_reweightBeforeTag))
            {
                int64_t            recorded;
                std::istringstream value(line.substr(sizeof(c_reweightBeforeTag) - 1));
                state.reweightBeforeSavedStep.reset();
                if (fields.insert(c_reweightBeforeTag).second && line.back() == '\n'
                    && (value >> recorded) && (value >> std::ws).eof())
                {
                    state.reweightBeforeSavedStep = recorded;
                }
                continue;
            }
            const std::vector<std::string>    fieldsInLine = splitGaMDInputLine(line);
            const ArrayRef<const std::string> columns(fieldsInLine);
            if (columns.empty())
            {
                continue;
            }
            const std::string& field = columns[0];
            const std::string  location =
                    std::string(filename) + ":" + std::to_string(lineNumber) + ": ";
            // 写入器总会结束这一行。缺少换行时，合法的数字前缀也可能是被截短的力常数。
            if (line.back() != '\n')
            {
                *error = location + "Incomplete GaMD restart line for '" + field + "'.";
                return std::nullopt;
            }
            if (!fields.insert(field).second)
            {
                *error = location + "Duplicate GaMD restart field '" + field + "'.";
                return std::nullopt;
            }
            int expectedColumns = 0;
            if (field == "version" || field == "saved_step" || field == "production_restart")
            {
                expectedColumns = 2;
            }
            else if (field == "replay_bias")
            {
                expectedColumns = 5;
            }
            else if (field == "params")
            {
                expectedColumns = 13;
            }
            else if (field == "statP" || field == "statD")
            {
                expectedColumns = 10;
            }
            else if (field == "windowP" || field == "windowD")
            {
                expectedColumns = 4;
            }
            else
            {
                *error = location + "Unknown GaMD restart field '" + field + "'.";
                return std::nullopt;
            }
            if (columns.ssize() < expectedColumns)
            {
                *error = location + "Invalid or incomplete GaMD restart field '" + field + "'.";
                return std::nullopt;
            }
            if (columns.ssize() > expectedColumns)
            {
                *error = location + "Unexpected trailing token in GaMD restart field '" + field
                         + "'.";
                return std::nullopt;
            }
            try
            {
                if (field == "version")
                {
                    state.version = intFromString(columns[1].c_str());
                }
                else if (field == "saved_step")
                {
                    state.savedStep = int64FromString(columns[1].c_str());
                }
                else if (field == "production_restart")
                {
                    const int productionRestart = intFromString(columns[1].c_str());
                    if (productionRestart != 0 && productionRestart != 1)
                    {
                        *error = location + "production_restart must be 0 or 1.";
                        return std::nullopt;
                    }
                    state.productionRestart    = (productionRestart == 1);
                    state.hasProductionRestart = true;
                }
                else if (field == "replay_bias")
                {
                    state.replayBias.thresholdP = doubleFromString(columns[1].c_str());
                    state.replayBias.kP         = doubleFromString(columns[2].c_str());
                    state.replayBias.thresholdD = doubleFromString(columns[3].c_str());
                    state.replayBias.kD         = doubleFromString(columns[4].c_str());
                }
                else if (field == "params")
                {
                    GaMDParameters& parameters     = state.parameters;
                    parameters.boostType           = intFromString(columns[1].c_str());
                    parameters.thresholdMode       = intFromString(columns[2].c_str());
                    parameters.potentialMode       = intFromString(columns[3].c_str());
                    parameters.dihedralMode        = intFromString(columns[4].c_str());
                    parameters.conventionalPrepEnd = int64FromString(columns[5].c_str());
                    parameters.conventionalEnd     = int64FromString(columns[6].c_str());
                    parameters.boostPrepLength     = int64FromString(columns[7].c_str());
                    parameters.boostLength         = int64FromString(columns[8].c_str());
                    parameters.averagingWindow     = int64FromString(columns[9].c_str());
                    parameters.reweightInterval    = int64FromString(columns[10].c_str());
                    parameters.potentialSigmaLimit = doubleFromString(columns[11].c_str());
                    parameters.dihedralSigmaLimit  = doubleFromString(columns[12].c_str());
                }
                else if (field == "statP")
                {
                    state.potentialStatistics = readStatsLine(columns);
                }
                else if (field == "statD")
                {
                    state.dihedralStatistics = readStatsLine(columns);
                }
                else if (field == "windowP")
                {
                    state.potentialWindow = readWindowStatsLine(columns);
                }
                else if (field == "windowD")
                {
                    state.dihedralWindow = readWindowStatsLine(columns);
                }
            }
            catch (const InvalidInputError&)
            {
                *error = location + "Invalid or incomplete GaMD restart field '" + field + "'.";
                return std::nullopt;
            }
        }
        input.close();
    }
    catch (const FileIOError& exception)
    {
        *error = "Failed while reading GaMD restart data: " + std::string(exception.what());
        return std::nullopt;
    }

    const char* requiredFields[] = { "version", "saved_step", "params", "statP", "statD" };
    for (int fieldIndex = 0; fieldIndex < 5; fieldIndex++)
    {
        if (fields.count(requiredFields[fieldIndex]) == 0)
        {
            *error = std::string("Missing GaMD restart field '") + requiredFields[fieldIndex] + "'.";
            return std::nullopt;
        }
    }
    if (state.version < 1 || state.version > 4)
    {
        *error = "Unsupported GaMD restart version " + std::to_string(state.version) + ".";
        return std::nullopt;
    }
    if (state.version >= 2 && (fields.count("windowP") == 0 || fields.count("windowD") == 0))
    {
        *error = "GaMD restart is missing window statistics.";
        return std::nullopt;
    }
    if (state.version >= 3 && !state.hasProductionRestart)
    {
        *error = "GaMD restart version " + std::to_string(state.version)
                 + " requires production_restart.";
        return std::nullopt;
    }
    // 连备份也先校验完整阶段参数，不能把坏计数恢复到正在运行的模拟。
    *error = gaMDStageParameterError(state.parameters);
    if (!error->empty())
    {
        return std::nullopt;
    }
    // 只有统计阶段的 v4 文件带回放参数，旧版不能混入这一行。
    const GaMDStage savedStage    = state.parameters.stageAt(state.savedStep);
    const auto& bias          = state.replayBias;
    const bool  hasReplayBias = fields.count("replay_bias") != 0;
    if (hasReplayBias != (state.version == 4)
        || (hasReplayBias && (state.productionRestart || !gaMDUpdatesStatistics(savedStage)))
        || !std::isfinite(bias.thresholdP) || !std::isfinite(bias.thresholdD)
        || !std::isfinite(bias.kP) || !std::isfinite(bias.kD) || bias.kP < 0 || bias.kD < 0)
    {
        *error = "Invalid or missing GaMD replay_bias for this restart version.";
        return std::nullopt;
    }
    if (state.savedStep < 0 || !validStats(state.potentialStatistics) || !validStats(state.dihedralStatistics)
        || (state.version >= 2
            && (!validWindowStats(state.potentialWindow) || !validWindowStats(state.dihedralWindow)))
        || state.parameters.reweightInterval <= 0 || !std::isfinite(state.parameters.potentialSigmaLimit)
        || !std::isfinite(state.parameters.dihedralSigmaLimit))
    {
        *error = "GaMD restart contains invalid or non-finite saved state.";
        return std::nullopt;
    }
    const auto& parameters      = state.parameters;
    const bool  usesPotential   = gaMDUsesPotentialBoost(parameters.boostType);
    const bool  usesDihedral    = gaMDUsesDihedralBoost(parameters.boostType);
    const bool  fixedProduction = state.productionRestart || savedStage == GaMDStage::Production;
    // 训练各段都按整窗对齐。准备段不采样，固定生产不再使用训练窗口。
    if (adaptiveStep && !fixedProduction)
    {
        int64_t expectedCount = 0;
        if (gaMDUpdatesStatistics(savedStage))
        {
            // v4 已计入保存步；旧版保存的是这一步求力前的状态。
            int64_t lastSample = state.savedStep;
            if (state.version < 4)
            {
                --lastSample;
            }
            expectedCount = lastSample % state.parameters.averagingWindow;
        }
        if (state.version == 1 && expectedCount != 0)
        {
            *error = "GaMD restart version 1 lacks the partial statistics window. "
                     "Resume at the first sample of a window or use a snapshot with window "
                     "statistics.";
            return std::nullopt;
        }
        // 在选择主文件或备份之前只检查实际参与训练的分量。
        if ((usesPotential && state.potentialWindow.count != expectedCount)
            || (usesDihedral && state.dihedralWindow.count != expectedCount))
        {
            *error = formatString("GaMD restart window count mismatch at step %" PRId64
                                  ": expected %" PRId64 " samples per active boost, got P=%" PRId64
                                  " and D=%" PRId64 ".",
                                  state.savedStep,
                                  expectedCount,
                                  state.potentialWindow.count,
                                  state.dihedralWindow.count);
            return std::nullopt;
        }
        if ((usesPotential && !consistentTrainingWindow(state.potentialWindow, state.potentialStatistics))
            || (usesDihedral && !consistentTrainingWindow(state.dihedralWindow, state.dihedralStatistics)))
        {
            *error = "GaMD training window has an inconsistent mean or M2.";
            return std::nullopt;
        }

        // 同步重放才使用步首参数。整窗结算可能刚学到首个偏置，不能要求步首和步末相等。
        if (hasReplayBias && state.savedStep == *adaptiveStep && savedStage == GaMDStage::BoostStatistics)
        {
            const bool missingPotential =
                    usesPotential && bias.kP == 0
                    && (bias.thresholdP != 0
                        || (expectedCount != 0 && state.potentialStatistics.forceConstant > 0));
            const bool missingDihedral =
                    usesDihedral && bias.kD == 0
                    && (bias.thresholdD != 0
                        || (expectedCount != 0 && state.dihedralStatistics.forceConstant > 0));
            if (missingPotential || missingDihedral)
            {
                *error = "GaMD replay_bias is missing a trained force constant.";
                return std::nullopt;
            }
        }
    }

    // ntcmd 当步只有 v4 已经完成训练结算。旧版步首的零参数仍要留给这一轮求力。
    const bool hasTrainedBias = fixedProduction || state.savedStep > parameters.conventionalEnd
                                || (hasReplayBias && state.savedStep == parameters.conventionalEnd)
                                || (!adaptiveStep && !state.hasProductionRestart);
    if (hasTrainedBias)
    {
        // 先排除无法用于生产的快照，再选主备文件，避免修复文本后才发现偏置不可用。
        if ((!adaptiveStep || parameters.stageAt(*adaptiveStep) == GaMDStage::Production)
            && ((usesPotential && state.potentialStatistics.forceConstant <= 0)
                || (usesDihedral && state.dihedralStatistics.forceConstant <= 0)))
        {
            *error = "GaMD production requires a positive trained force constant for each enabled "
                     "boost.";
            return std::nullopt;
        }
        if ((usesPotential
             && !consistentTrainedBias(
                     state.potentialStatistics, parameters.potentialMode, parameters.potentialSigmaLimit))
            || (usesDihedral
                && !consistentTrainedBias(
                        state.dihedralStatistics, parameters.dihedralMode, parameters.dihedralSigmaLimit)))
        {
            *error =
                    "GaMD trained threshold or force constant disagrees with the saved statistics.";
            return std::nullopt;
        }
    }
    return state;
}

//! A legacy step-start snapshot must replay its pending statistics sample.
bool canContinueAfter(const std::optional<GaMDRestartState>& state, int64_t step)
{
    return state && step > 0 && state->savedStep == step - 1
           && (state->productionRestart || state->version == 4
               || !gaMDUpdatesStatistics(state->parameters.stageAt(state->savedStep)));
}

} // namespace

void GaMDRuntime::loadRestartStateIfNeeded(int64_t step, bool fromCheckpoint)
{
    const bool explicitProductionRestart = parameters_.restartMode != 0;
    // 步号本身不能区分新任务和原生续跑。新任务不得误接旧输出。
    if (!fromCheckpoint)
    {
        if (fileExists("gamd-reweight.dat") || fileExists("gamd-para.dat")
            || (!explicitProductionRestart
                && (fileExists("gamd-restart.dat") || fileExists("gamd-restart-prev.dat"))))
        {
            GMX_THROW(InconsistentInputError(
                    "A fresh GaMD run found existing GaMD output/restart files in the working "
                    "directory. Use a clean directory or continue with the matching checkpoint."));
        }
        if (!explicitProductionRestart)
        {
            if (step > parameters_.conventionalPrepEnd + 1)
            {
                GMX_THROW(InconsistentInputError(
                        "GaMD init-step skips training samples. Start before training, continue "
                        "with a matching checkpoint, or supply a trained restart with "
                        "irest_gamd=1."));
            }
            return;
        }
    }

    const char* restartFilename = "gamd-restart.dat";
    std::string currentError;
    std::optional<int64_t> adaptiveStep;
    if (fromCheckpoint && !explicitProductionRestart)
    {
        adaptiveStep = step;
    }
    auto state = readGaMDRestartState(restartFilename, adaptiveStep, &currentError);
    if (fromCheckpoint && (!state || state->savedStep != step))
    {
        // 先选与原生检查点完全匹配的文件，再考虑已结算的前一步。
        std::string previousError;
        auto previous = readGaMDRestartState("gamd-restart-prev.dat", adaptiveStep, &previousError);
        if (previous
            && (previous->savedStep == step
                || (!canContinueAfter(state, step) && canContinueAfter(previous, step))))
        {
            preservePreviousRestart_ = true;
            restartFilename          = "gamd-restart-prev.dat";
            state                    = std::move(previous);
            GMX_LOG(diagnostics_.logger().warning)
                    .asParagraph()
                    .appendTextFormatted(
                            "[GaMD WARNING] Current restart does not match checkpoint step %" PRId64
                            "; using validated %s saved_step=%" PRId64 ". %s\n",
                            step,
                            restartFilename,
                            state->savedStep,
                            currentError.c_str());
        }
        else if (!canContinueAfter(state, step))
        {
            GMX_THROW(InconsistentInputError(
                    formatString("No valid GaMD restart matches checkpoint step %" PRId64
                                 ". Restore the matching "
                                 "GaMD snapshot. A legacy statistics step must be replayed from "
                                 "its own checkpoint. %s %s",
                                 step,
                                 currentError.c_str(),
                                 previousError.c_str())));
        }
    }
    if (!state)
    {
        GMX_THROW(InconsistentInputError(formatString(
                "GaMD restart '%s' is missing or invalid: %s", restartFilename, currentError.c_str())));
    }

    const GaMDRestartState& savedState      = *state;
    const GaMDParameters&   savedParameters = savedState.parameters;
    // 和 gamd.in 的必填规则一致，未启用分量的默认值不会改变轨迹。
    const bool potentialMismatch =
            gaMDUsesPotentialBoost(parameters_.boostType)
            && (savedParameters.potentialMode != parameters_.potentialMode
                || std::abs(savedParameters.potentialSigmaLimit - parameters_.potentialSigmaLimit) > 1e-9);
    const bool dihedralMismatch =
            gaMDUsesDihedralBoost(parameters_.boostType)
            && (savedParameters.dihedralMode != parameters_.dihedralMode
                || std::abs(savedParameters.dihedralSigmaLimit - parameters_.dihedralSigmaLimit) > 1e-9);
    const bool physicsParamsMismatch = savedParameters.boostType != parameters_.boostType
                                       || savedParameters.thresholdMode != parameters_.thresholdMode
                                       || potentialMismatch || dihedralMismatch;
    const bool stageParamsMismatch =
            (savedParameters.conventionalPrepEnd != parameters_.conventionalPrepEnd
             || savedParameters.conventionalEnd != parameters_.conventionalEnd
             || savedParameters.boostPrepLength != parameters_.boostPrepLength
             || savedParameters.boostLength != parameters_.boostLength
             || savedParameters.averagingWindow != parameters_.averagingWindow);

    // 只检查会影响物理轨迹/boost 的参数。
    // reweight_nst 只影响输出格式，不影响动力学，因此不作为拒绝条件。
    // irest_gamd 模式下，ntcmd/nteb/ntave 等分段控制参数允许在 gamd.in 中
    // 置零；生产阶段直接从 restart 状态起步时，它们不再控制动力学流程。
    if (physicsParamsMismatch || (!explicitProductionRestart && stageParamsMismatch))
    {
        GMX_THROW(InconsistentInputError(
                formatString("Current gamd.in does not match GaMD restart '%s'; refusing an "
                             "inconsistent continuation (irest_gamd=%d).",
                             restartFilename,
                             parameters_.restartMode)));
    }

    if (fromCheckpoint && savedState.productionRestart && parameters_.stageAt(step) != GaMDStage::Production)
    {
        GMX_THROW(InconsistentInputError("Continue this production checkpoint with irest_gamd=1."));
    }
    // 转生产直接使用步末统计。只有原轨迹从相同步号重算时才重放步首偏置。
    if (!explicitProductionRestart && savedState.version == 4 && savedState.savedStep == step)
    {
        replayStep_    = step;
        stepPlan_.bias = savedState.replayBias;
    }
    potentialStatistics_ = savedState.potentialStatistics;
    dihedralStatistics_  = savedState.dihedralStatistics;
    if (savedState.version >= 2)
    {
        potentialWindowStatistics_ = savedState.potentialWindow;
        dihedralWindowStatistics_  = savedState.dihedralWindow;
    }
    else
    {
        potentialWindowStatistics_ = {};
        dihedralWindowStatistics_  = {};
    }

    const bool inferredProductionRestart = explicitProductionRestart && !savedState.hasProductionRestart
                                           && savedState.savedStep < savedParameters.conventionalEnd;
    const bool restartFileIsProductionRestart = savedState.productionRestart || inferredProductionRestart;
    if (explicitProductionRestart)
    {
        const int64_t restartNtcmd = savedParameters.conventionalEnd;
        const int64_t restartNteb  = savedParameters.boostLength;

        if (savedState.savedStep < restartNtcmd && !restartFileIsProductionRestart)
        {
            GMX_THROW(InconsistentInputError(formatString(
                    "irest_gamd = %d requires GaMD parameters that were already initialized, "
                    "but gamd-restart.dat was saved at step %" PRId64 " before ntcmd = %" PRId64 ".",
                    parameters_.restartMode,
                    savedState.savedStep,
                    restartNtcmd)));
        }

        // 显式转入生产也不能跳过旧版尚未结算的样本。
        if (savedState.version < 4 && !restartFileIsProductionRestart
            && gaMDUpdatesStatistics(savedParameters.stageAt(savedState.savedStep)))
        {
            GMX_THROW(InconsistentInputError(
                    "This legacy GaMD snapshot lacks the saved adaptive sample. Replay its "
                    "matching checkpoint with irest_gamd=0 before transferring parameters."));
        }

        // 同步号从训练改为生产时，求力参数可能已经更新。先让新权重通过检查，再替换旧行。
        replaceTrainingRows_ = fromCheckpoint && !restartFileIsProductionRestart
                               && savedParameters.stageAt(step) != GaMDStage::Production;

        // In irest_gamd mode the stage-control counters can be omitted from
        // gamd.in. Keep the values from the restart file for provenance/output.
        parameters_.conventionalPrepEnd = savedParameters.conventionalPrepEnd;
        parameters_.conventionalEnd     = savedParameters.conventionalEnd;
        parameters_.boostPrepLength     = savedParameters.boostPrepLength;
        parameters_.boostLength         = savedParameters.boostLength;
        parameters_.averagingWindow     = savedParameters.averagingWindow;

        if (inferredProductionRestart)
        {
            GMX_LOG(diagnostics_.logger().info)
                    .asParagraph()
                    .appendTextFormatted(
                            "[GaMD INFO] Inferred production_restart=1 from gamd-restart.dat "
                            "because saved_step=%" PRId64 " is smaller than ntcmd=%" PRId64
                            ". "
                            "This is expected for restart files written by a prior irest_gamd "
                            "production run.\n",
                            savedState.savedStep,
                            restartNtcmd);
        }

        GMX_LOG(diagnostics_.logger().info)
                .asParagraph()
                .appendTextFormatted(
                        "[GaMD INFO] irest_gamd=%d ignores ntcmdprep/ntcmd/ntebprep/nteb "
                        "from gamd.in and uses the values stored in gamd-restart.dat.\n",
                        parameters_.restartMode);

        // 生产快照的步号从 0 重新计起，不能拿来判断训练是否做完。
        if (!restartFileIsProductionRestart && savedState.savedStep < restartNtcmd + restartNteb)
        {
            GMX_LOG(diagnostics_.logger().warning)
                    .asParagraph()
                    .appendTextFormatted(
                            "[GaMD WARNING] irest_gamd=%d loaded saved_step=%" PRId64
                            " before the "
                            "adaptive boost-stat stage ended at step=%" PRId64
                            ". "
                            "The new simulation will enter production immediately using the "
                            "latest saved GaMD parameters.\n",
                            parameters_.restartMode,
                            savedState.savedStep,
                            restartNtcmd + restartNteb);
        }

        if (fromCheckpoint)
        {
            GMX_LOG(diagnostics_.logger().info)
                    .asParagraph()
                    .appendTextFormatted(
                            "[GaMD INFO] Continued irest_gamd production from %s "
                            "saved_step=%" PRId64 " at checkpoint step=%" PRId64
                            "; text outputs are "
                            "reconciled to the checkpoint.\n",
                            restartFilename,
                            savedState.savedStep,
                            step);
        }
        else
        {
            GMX_LOG(diagnostics_.logger().info)
                    .asParagraph()
                    .appendTextFormatted(
                            "[GaMD INFO] Loaded GaMD restart state from saved_step=%" PRId64
                            " for a "
                            "new simulation with irest_gamd=%d; forcing GaMD production stage "
                            "from step=%" PRId64 ".\n",
                            savedState.savedStep,
                            parameters_.restartMode,
                            step);
        }
    }
    else
    {
        GMX_LOG(diagnostics_.logger().info)
                .asParagraph()
                .appendTextFormatted(
                        "[GaMD INFO] Loaded GaMD restart state from %s saved_step=%" PRId64
                        " for "
                        "continued step=%" PRId64
                        "; text outputs are reconciled to the checkpoint.\n",
                        restartFilename,
                        savedState.savedStep,
                        step);
    }

    if (fromCheckpoint)
    {
        const auto recorded = savedState.reweightBeforeSavedStep;
        if (recorded && (*recorded == -1 || (*recorded > 0 && *recorded < savedState.savedStep)))
        {
            previousReweightStep_ = *recorded;
        }
        else
        {
            // 旧快照没有实际输出进度。另起生产或改过间隔时，只能估计。
            const int64_t before  = savedState.savedStep - 1;
            const int64_t lastRow = before - before % savedParameters.reweightInterval;
            if (lastRow > 0
                && (restartFileIsProductionRestart
                    || savedParameters.stageAt(lastRow) >= GaMDStage::BoostPreparation))
            {
                previousReweightStep_  = lastRow;
                estimatedReweightStep_ = true;
            }
        }
        if (!replaceTrainingRows_)
        {
            reconcileTextOutput(savedState.savedStep, step);
        }
    }
}

void GaMDRuntime::reconcileTextOutput(int64_t throughStep, int64_t replayStep)
{
    const auto& logger = diagnostics_.logger();
    // 重整参数表之前释放权重表。重放步仍在表中也不能证明前一条记录完整。
    {
        const auto rows = reconcileGaMDTextFile(
                "gamd-reweight.dat", 9, parameters_.boostType, throughStep, replayStep, logger);
        const auto    replay   = rows.lower_bound(replayStep);
        const int64_t retained = replay == rows.begin() ? -1 : std::prev(replay)->first;
        if (previousReweightStep_ > 0
            && (estimatedReweightStep_ ? retained < previousReweightStep_
                                       : rows.count(previousReweightStep_) == 0))
        {
            GMX_LOG(logger.warning)
                    .asParagraph()
                    .appendTextFormatted(
                            "[GaMD WARNING] gamd-reweight.dat %s step %" PRId64
                            ", but the last row before replay is %s. Check the original output "
                            "before reweighting.\n",
                            estimatedReweightStep_ ? "may be incomplete. A constant interval from "
                                                     "step 0 would imply"
                                                   : "is incomplete. The snapshot records",
                            previousReweightStep_,
                            retained < 0 ? "none" : std::to_string(retained).c_str());
        }
        previousReweightStep_ = retained;
        lastReweightStep_     = rows.empty() ? -1 : rows.rbegin()->first;
    }
    const auto parameters = reconcileGaMDTextFile(
            "gamd-para.dat", c_parameterColumns, parameters_.boostType, throughStep, replayStep, logger);
    retainedParameterStep_ = parameters.count(replayStep) ? replayStep : -1;
}

GaMDRuntime::~GaMDRuntime()
{
    try
    {
        closeOutputFiles();
    }
    GMX_CATCH_ALL_AND_EXIT_WITH_FATAL_ERROR;
}

void GaMDRuntime::closeOutputFiles()
{
    if (reweightFile_ != nullptr && std::fclose(reweightFile_.release()) != 0)
    {
        GMX_THROW(FileIOError("Failed to close gamd-reweight.dat."));
    }
    if (parameterFile_ != nullptr && std::fclose(parameterFile_.release()) != 0)
    {
        GMX_THROW(FileIOError("Failed to close gamd-para.dat."));
    }
}

namespace
{

/*! \internal \brief Writes enabled statistics or the compatible NaN placeholder columns. */
void writeGaMDEnergyStatisticsColumns(FILE* file, bool enabled, const GaMDEnergyStatistics& statistics)
{
    const char* columnFormat = " %18.9g %18.9g %18.9g %18.9g %18.9g %18.9g %18.9g";
    if (enabled)
    {
        std::fprintf(file,
                     columnFormat,
                     statistics.maximum,
                     statistics.minimum,
                     statistics.average,
                     statistics.deviation,
                     statistics.threshold,
                     statistics.k0,
                     statistics.forceConstant);
    }
    else
    {
        const double unavailable = std::numeric_limits<double>::quiet_NaN();
        std::fprintf(
                file, columnFormat, unavailable, unavailable, unavailable, unavailable, unavailable, unavailable, unavailable);
    }
}

} // namespace

void GaMDRuntime::writeParameterLine(int64_t step, bool flushOutput)
{
    if (parameters_.parameterInterval <= 0)
    {
        return;
    }

    if (stepPlan_.bias.stage < GaMDStage::ConventionalStatistics || step == 0)
    {
        return;
    }

    if (step % parameters_.parameterInterval != 0)
    {
        return;
    }

    if (step == retainedParameterStep_)
    {
        return;
    }

    FILE* fp = openGaMDTextOutput(&parameterFile_, "gamd-para.dat", c_parameterFileHeader);

    const bool hasP = gaMDUsesPotentialBoost(parameters_.boostType);
    const bool hasD = gaMDUsesDihedralBoost(parameters_.boostType);

    if (std::fprintf(fp,
                     "%10" PRId64 " %12" PRId64 " %6d",
                     parameters_.parameterInterval,
                     step,
                     static_cast<int>(stepPlan_.bias.stage))
        < 0)
    {
        GMX_THROW(FileIOError(formatString("Failed to write gamd-para.dat at step %" PRId64 ".", step)));
    }
    writeGaMDEnergyStatisticsColumns(fp, hasP, potentialStatistics_);
    writeGaMDEnergyStatisticsColumns(fp, hasD, dihedralStatistics_);
    if (std::fputc('\n', fp) == EOF || (flushOutput && std::fflush(fp) != 0) || std::ferror(fp) != 0)
    {
        GMX_THROW(FileIOError(formatString("Failed to flush gamd-para.dat at step %" PRId64 ".", step)));
    }
}

void GaMDRuntime::writeReweightRecord(int64_t step, const GaMDStepResult& record, bool flushOutput)
{
    if (stepPlan_.bias.stage < GaMDStage::BoostPreparation)
    {
        return;
    }

    if (step == 0)
    {
        return;
    }

    // 输入校验已保证 reweight_nst 为正，取余前不必再检查。
    if (step % parameters_.reweightInterval != 0)
    {
        return;
    }

    if (step == lastReweightStep_)
    {
        return;
    }

    FILE* fp = openGaMDTextOutput(&reweightFile_, "gamd-reweight.dat", c_reweightFileHeader);

    // 重加权文件按 kcal/mol 记录能量，先把 kJ/mol 换算过来。
    constexpr double c_kJToKcal = 1.0 / c_cal2Joule;

    const double potentialEnergyKcal    = record.potentialEnergy * c_kJToKcal;
    const double dihedralEnergyKcal     = record.dihedralEnergy * c_kJToKcal;
    const double potentialBoostKcal     = record.boostP * c_kJToKcal;
    const double dihedralBoostKcal      = record.boostD * c_kJToKcal;
    const double effectiveDihedralScale = record.scaleP * record.scaleD;

    if (std::fprintf(fp,
                     "%10" PRId64 " %12" PRId64
                     " %20.9f %20.9f %14.9f %14.9f %14.9f %20.9f %20.9f\n",
                     parameters_.reweightInterval,
                     step,
                     potentialEnergyKcal,
                     dihedralEnergyKcal,
                     record.scaleP,
                     record.scaleD,
                     effectiveDihedralScale,
                     potentialBoostKcal,
                     dihedralBoostKcal)
                < 0
        || (flushOutput && std::fflush(fp) != 0) || std::ferror(fp) != 0)
    {
        GMX_THROW(FileIOError(formatString(
                "Failed to write or flush gamd-reweight.dat at step %" PRId64 ".", step)));
    }
    previousReweightStep_ = std::exchange(lastReweightStep_, step);
}

} // namespace gmx
//! \endcond

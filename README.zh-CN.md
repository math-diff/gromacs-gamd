# GROMACS 2025.4 · GPU 加速版 GaMD v2.2.1

[English](README.md) | **简体中文**

本项目在 GROMACS 2025.4 的基础上实现了高斯加速分子动力学（Gaussian accelerated molecular dynamics，GaMD）。你可以在 CPU 或 NVIDIA GPU 上运行模拟，选择对总势能、二面角势能或两者同时施加偏置。

[编译与安装](#编译与安装) · [快速上手](#快速上手) · [断点续跑](#断点续跑与转入生产阶段) · [重加权](#固定偏置重加权) · [常见问题](#常见问题)

本项目是 **GROMACS 的非官方修改版**。如遇本版本特有的问题，请到 [项目问题页](https://github.com/math-diff/gromacs-gamd/issues) 反馈。

## 运行模式

- **CPU 参考模式**（`-update cpu`）：由 CPU 对力进行 GaMD 修正。
- **GPU 常驻模式**（`-update gpu`）：由 GPU 对力进行 GaMD 修正。条件允许时，程序会分批处理能量输出，并使用 CUDA Graph 加速。

两种模式都支持从检查点续跑。偏置势公式和参数定义见 [GaMD 参考手册](docs/reference-manual/special/gamd.rst)，力修正、GPU 调度和检查点处理的实现见 [开发者指南](docs/dev-manual/gamd-upstream.rst)。

## GPU 运行要求

使用 GPU 常驻模式时，需要满足以下条件：

- 在 Linux 上编译支持 NVIDIA CUDA 的混合精度版本。
- 使用一张 GPU 和一个负责粒子间相互作用的进程（PP rank），即 `-ntmpi 1`。
- 非键相互作用、PME 长程静电、成键相互作用和积分更新均在 GPU 上执行。
- 不使用空间域分解、独立的 PME 进程或多时间步积分（MTS）。
- 设置 `nstfout = 0`。当前 GPU 路径不支持将 GaMD 修正后的力写入轨迹。
- 不启用压力耦合，或使用各向同性（`isotropic`）或半各向同性（`semiisotropic`）的 C-rescale 压力耦合。

如果所选配置不支持 GPU 更新，程序会在动力学开始前报错，不会自动改用其他 GaMD 算法。

## 编译与安装

### 环境依赖

- CMake 3.28 或更高版本。
- GROMACS 2025.4 支持的 C++17 编译器。
- GPU 常驻模式需要 CUDA Toolkit 12.1 或更高版本，以及与之兼容的 NVIDIA 驱动。
- 单精度 FFTW 库，或者允许 CMake 自动下载并编译 FFTW。

完整的 GROMACS 编译说明见 [安装指南](docs/install-guide/index.rst)。

### 编译 CUDA 版本

以下命令检出 `v2.2.1` 标签，并将程序安装到默认目录 `/usr/local/gromacs`。执行 `make install` 时需要对该目录有写入权限。

```bash
git clone --branch v2.2.1 https://github.com/math-diff/gromacs-gamd.git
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

## 快速上手

以下示例从一个**已经完成能量最小化和平衡**的 GROMACS 体系开始。请先确认力场、拓扑和常规 MD 设置适合你的体系。

### 1. 在 MDP 文件中启用 GaMD

在用于生成 TPR 的 `gamd.mdp` 中设置：

```ini
integrator    = md
gamd          = yes
nstcalcenergy = 1
nstfout       = 0
```

**请使用本版本的 `gmx grompp` 生成 TPR。** 如果 TPR 中没有启用 GaMD，即使运行目录中有 `gamd.in`，程序也只会运行常规 MD。

GaMD 需要每一步的势能，因此 CPU 和 GPU 模式都要求 `integrator = md` 和 `nstcalcenergy = 1`。不支持 `mdrun -rerun`。请根据体系设置温度耦合、约束、截断半径和输出间隔。

### 2. 创建 `gamd.in`

`mdrun` 从**启动命令时所在的目录**读取 `gamd.in`。`grompp` 不会把这个文件的内容写入 TPR。

下面是从头开始训练的双重偏置示例。各阶段长度的单位是 **MD 步数**，不是皮秒（ps）。实际步数应根据体系和模拟方案确定。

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

参数名不能重复，程序会拒绝未知参数、非法数值以及参数值后多余的非注释内容。允许空行和以 `#` 或 `;` 开头的注释行。

### 3. 生成 `gamd.tpr`

```bash
gmx grompp \
  -f gamd.mdp \
  -c equilibrated.gro \
  -p topol.top \
  -o gamd.tpr
```

如需从检查点读取状态或指定索引文件，可按常规 GROMACS 流程分别添加 `-t` 和 `-n`。

### 4. 启动 GPU 模拟

在同时包含 `gamd.tpr` 和 `gamd.in` 的目录中运行：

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

查看 `gamd.log`，确认程序选择了哪种执行模式：

```bash
grep -E "GaMD execution mode|CUDA Graph eligibility" gamd.log
```

如果已启用 GPU 常驻模式，且当前配置允许使用 CUDA Graph，日志中会出现：

```text
GaMD execution mode: GPU resident.
CUDA Graph eligibility enabled automatically for GPU-resident GaMD.
```

有些势能项只能在 CPU 上计算，例如 `DispCorr = EnerPres` 对应的色散校正、伞形势，或带净电荷体系的 PME 均匀背景电荷校正。这时，GPU 仍然负责更新坐标，CPU 则在每一步根据完整势能计算力的缩放权重。这些步骤不使用延后能量输出或 CUDA Graph 重放。此类配置下，请勿设置 `GMX_GAMD_GPU_ENERGY_SHADOW`。

## 偏置模式与模拟阶段

### 偏置模式

| `igamd` | 偏置对象 | 必填的阈值策略和标准差上限 |
| ---: | --- | --- |
| `1` | 总势能 | `iEP`、`sigma0P` |
| `2` | 二面角势能 | `iED`、`sigma0D` |
| `3` | 双重偏置：先对二面角势能加偏置，再对包含该偏置的总势能加偏置 | `iEP`、`sigma0P`、`iED`、`sigma0D` |

`iEP` 和 `iED` 分别控制总势能和二面角势能的阈值策略。`1` 表示使用下界，`2` 表示先尝试上界，不满足条件时回退到下界。`sigma0P` 和 `sigma0D` 的输入单位为 kcal/mol，程序内部会换算成 kJ/mol。

续跑时，`igamd`、兼容参数 `iE` 以及已启用偏置的阈值策略和标准差上限都必须与训练时一致。只启用一种偏置时，可以省略另一种偏置的参数。`iE` 必须是 `1` 或 `2`，但不会覆盖 `iEP` 或 `iED`。

### 自适应训练的五个阶段

当 `irest_gamd 0` 时，模拟按以下顺序进行。`step` 表示当前 MD 步号。

| 阶段 | 步号范围 | 程序执行的操作 |
| ---: | --- | --- |
| 1 | `step <= ntcmdprep` | 常规 MD 准备，不更新统计量 |
| 2 | `ntcmdprep < step <= ntcmd` | 统计常规 MD 的势能，确定初始偏置参数 |
| 3 | `ntcmd < step <= ntcmd + ntebprep` | 开始施加偏置，暂不更新统计量 |
| 4 | `ntcmd + ntebprep < step <= ntcmd + nteb` | 在施加偏置的同时更新统计量和偏置参数 |
| 5 | `step > ntcmd + nteb` | 固定训练得到的参数，开始生产采样 |

要获得生产轨迹，模拟的最后一步必须超过 `ntcmd + nteb`。`ntcmdprep`、`ntcmd`、`ntebprep`、`nteb` 都必须是统计窗口长度 `ntave` 的整数倍，并满足：

```text
0 <= ntcmdprep < ntcmd
0 <= ntebprep  < nteb
ntave >= 2
```

- `reweight_nst` 指定每隔多少步写入一次重加权记录，必须为正整数。
- `para_nst` 指定参数记录的输出间隔。设为 `0` 时，不输出参数变化记录。

训练时每个统计窗口至少需要两个样本。进入生产阶段前，每个已启用的偏置都必须得到正的力常数。新建的自适应模拟不能跳过第一个统计样本。要继续训练，请使用匹配的检查点；要从训练结果开始新的生产段，请使用已完成训练的 GaMD 快照。

### 力的缩放权重低于 0.01 时会怎样？

**第 3、4 阶段（训练）：** 程序将该分量的权重限制在 0.01，并从这个位置沿二次偏置势的切线延伸，使记录的偏置能与实际施加的力一致。双重偏置时，先按这一规则计算二面角偏置，再将其用于总势能偏置的计算。

**第 5 阶段（生产）：** 程序直接使用二次偏置势的原始权重，不设下限。当 `k0 = 1` 或采用上界阈值时，能量降到训练中的最低值，权重就正好为 0，所以权重接近 0 属于正常情况，小体系尤其常见。能量再低，权重会变为负值，它所缩放的力随之反向。

记录的偏置始终与实际施加的力一致，所以负权重本身不会使重加权失效。重加权的精度仍取决于采样是否充分，以及偏置能量的分布。

生产阶段的权重低于 -0.01 时，日志会给出警告，每个偏置分量在一次 `mdrun` 运行中只提示一次。如果 `gamd-reweight.dat` 中经常出现负权重，请延长训练后重新开始生产。

旧版本的行为不同：

- `v2.2` 和最初发布的 `v2.2.1`（提交 `787472d`，已于 2026 年 12 月 29 日替换）会在生产阶段权重低于 0.01 时停止运行，重新下载 `v2.2.1` 即可避免。用这两个版本跑完、没有因此停止的轨迹仍然有效。
- v2.2 之前的版本会截断权重，却不调整记录的能量。每个偏置分量在一次运行中只警告一次，训练时警告过之后，生产阶段的截断就不再提示。因此，只要一次运行在任何阶段报告过权重截断，就不要使用它的生产样本；如果在训练中触及下限，请重新训练。

## 使用 C-rescale 进行 NPT 模拟

在 `-update gpu` 模式下进行 NPT 模拟时，只支持 C-rescale 压力耦合，耦合类型可选各向同性或半各向同性。

**各向同性示例：**

```ini
pcoupl          = C-rescale
pcoupltype      = isotropic
nstpcouple      = 100
tau-p           = 5.0
compressibility = 4.5e-5
ref-p           = 1.0
```

**半各向同性示例：**

```ini
pcoupl          = C-rescale
pcoupltype      = semiisotropic
nstpcouple      = 100
tau-p           = 5.0
compressibility = 4.5e-5 4.5e-5
ref-p           = 1.0 1.0
```

以上数值仅作示例，请按实际体系选择压力耦合参数。需要调压时，程序将当前步经 GaMD 修正的维里张量传回 CPU，供 C-rescale 使用。其余符合条件的步骤仍可重放 CUDA Graph。

程序分别按设定的间隔为温度耦合采样、去除质心运动，不受 `nstlog` 或 `nstenergy` 影响。即使延后处理能量记录，输出坐标和速度时也会等待对应的 GPU 更新完成。

## 固定偏置重加权

**先筛选生产阶段，再按 MD 步号对齐轨迹和偏置能。** `gamd-reweight.dat` 从第 3 阶段就开始记录，因此不能把整个文件都当作生产数据。

1. **只选第 5 阶段。** 对于 `irest_gamd 0` 的连续模拟，只保留 `step > ntcmd + nteb` 的记录。例如，训练在第 30 步结束，第 31 步才是生产第一步。若用 `irest_gamd 1` 显式转入生产，则从实际切换的那一步或新生产段的起点开始。文件中可能仍有更早的训练记录。
2. **按步号匹配，不按行号匹配。** `gamd-reweight.dat` 的第 2 列是 MD 步号。只使用轨迹和重加权文件中同时存在的步号。双重偏置的总偏置能为**第 8 列与第 9 列之和**，单位为 **kcal/mol**。
3. **用 `gamd-para.dat` 查看训练过程。** 第 3 列是阶段编号，能量单位为 **kJ/mol**。参数记录的是该步结束时的更新结果。例如，第 30 步求力时用的是更新前的参数，更新后的参数从第 31 步起才生效。如果 `para_nst` 大于 1，上一行也未必对应上一步。因此，分析时请直接读取 `gamd-reweight.dat` 中实际施加的偏置能。

以[快速上手](#快速上手)中的设置为例，`ntcmd + nteb = 2,000,000`，生产从第 2,000,001 步开始。由于 `reweight_nst = 50`，生产阶段的第一条重加权记录在第 2,000,050 步。只有当轨迹也保存了该步时，才能用这条记录对相应的帧做重加权。

## 断点续跑与转入生产阶段

GaMD 在当前工作目录使用固定文件名。**每次独立模拟、每个副本都应使用单独的目录。**

### 继续一次中断的模拟

将匹配的 GROMACS 检查点和该次运行的全部 GaMD 文件保存在一起，在原目录执行：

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

正常续跑时，保持原来的 `irest_gamd` 设置。**不要手动拼接 `gamd-reweight.dat` 或 `gamd-para.dat`。** 程序会根据保存的步号核对两个文件，避免重复记录。即使使用 `-noappend`，从检查点续跑仍需要兼容的 GaMD 快照。

恢复时，程序优先选择与检查点步号完全匹配的快照。主快照未通过校验时，程序会先尝试兼容的备份，再修改输出文件。若找不到有效快照，请恢复相互匹配的检查点和快照，不要手动修改其中的数字。

**快照与输出文件的校验规则：**

- 旧格式的训练快照若保存在本步计入统计之前，续跑时必须重放该步。格式版本 1 不保存未完成窗口的统计量，因此只能在统计窗口的第一个样本处恢复训练，或改用匹配的新版快照。
- 恢复训练时，窗口样本数必须与保存的步号一致。非空窗口的均值必须落在已采样的能量范围内；样本数为 0 或 1 时，离均差平方和（M2）必须为 0。
- 程序会检查重放该步时用到的力常数；若恢复后的偏置取决于已训练的参数，还会根据保存的统计量核对阈值和力常数。
- 快照中每行都必须以换行符结束。即使被截断的数字仍能解析，缺少行尾换行符的记录也无效。
- 重加权文件中的数值都必须是有限数。`gamd-para.dat` 只允许未启用的偏置分量对应的参数列出现 `NaN`。检查点所在步的损坏记录可以重新生成；更早的记录如果不完整，需要从完好的副本恢复，不能猜测缺失的数字。

**从训练检查点显式转入生产：** 如果把 `irest_gamd` 改为 `1`，程序会先校验新的生产权重，再替换切换步的训练记录。此前完整的记录会保留；新的参数和重加权记录按生产阶段设置的间隔输出。

**GPU 常驻模式续跑：** 如果检查点中的半步动能已过时，程序可根据保存的速度重建它。若前一步去除了质心运动或缩放了模拟盒，程序会保留原来的动能张量，因为采样发生在这些操作之前。续跑不会改写已有轨迹帧。对于在 CUDA Graph 输出同步问题修复前生成的轨迹，应先核对两次主机更新之间写出的帧与步号是否匹配，再做重加权。若延迟随时间变化，统一平移帧编号无法修正。

### 用训练结果开始新的生产段

请准备一个**干净的输出目录**，放入以下文件：

- 按 GROMACS 常规续跑流程生成的生产用 TPR；
- 完成平衡和自适应训练后保存的 `gamd-restart.dat`；
- 将 `irest_gamd` 设为 `1` 的生产用 `gamd.in`。

此时程序会从快照读取原有的阶段设置，`gamd.in` 中可以省略各阶段的步数。双重偏置的最简生产输入示例如下：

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

请按[偏置模式](#偏置模式)中的规则核对参数。除非是在继续同一个检查点对应的模拟，否则不要把旧的 `gamd-reweight.dat` 或 `gamd-para.dat` 复制到新的生产目录。

如果自适应模拟恰好在 `ntcmd + nteb` 这一步结束，请使用本版本写出的**格式版本 4** 快照。它包含最后一个样本的统计结果，以及续跑时重放该步所需的偏置参数。只支持格式版本 1–3 的旧程序无法读取这种快照。准备阶段和生产阶段仍使用格式版本 3。

若旧程序恰好停在这个边界，且快照只保存了步首状态，请先用匹配的检查点和 `irest_gamd 0` 至少再跑一步，补齐最后一次统计更新后再转移参数。

### 重启文件

| 文件 | 用途 |
| --- | --- |
| `gamd-restart.dat` | 最近一次完整保存的 GaMD 统计量和参数 |
| `gamd-restart-prev.dat` | 用于检查点恢复的备份；中间阶段导出快照时，会保留与检查点匹配的那一份 |
| `gamd-restart.dat.tmp` | 原子替换文件时使用的临时文件，不应作为主要重启输入 |

迁移或归档运行中的模拟时，请将 `gamd-restart.dat`、`gamd-restart-prev.dat` 与匹配的 `.cpt` 文件放在一起。

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `gamd-reweight.dat` | 第 3–5 阶段的未加偏置的势能、力的缩放权重和当步实际施加的偏置能；能量单位为 kcal/mol |
| `gamd-para.dat` | 当前阶段以及本步统计更新后的参数；能量单位为 kJ/mol |
| `gamd-restart.dat` | 可用于重启的 GaMD 统计量和已训练参数 |
| `gamd-restart-prev.dat` | 用于中断恢复的上一份 GaMD 快照 |
| `gamd.log`、`gamd.edr`、`gamd.xtc`、`gamd.cpt` 等 | 由 `-deffnm gamd` 指定前缀的 GROMACS 标准输出文件 |

GaMD 专用文件的名称固定，`-deffnm` 不会改变这些文件的名称。

## 当前限制

- GPU 常驻模式仅支持 CUDA 混合精度版本，使用一个 PP 进程（`-ntmpi 1`）和一张 GPU。
- 不支持空间域分解、独立的 PME 进程、多时间步积分或多 GPU GaMD。
- GPU 更新需要同时指定 `-nb gpu -pme gpu -bonded gpu -update gpu`。由于不支持输出经 GaMD 修正的力轨迹，必须设置 `nstfout = 0`。
- GPU 更新下的 NPT 模拟仅支持各向同性和半各向同性的 C-rescale 压力耦合。GPU 上的动能历史记录最多支持两个温度耦合组。
- GaMD 不支持壳层弛豫和柔性约束。
- 各副本应独立运行，不要使用 `-replex`。当偏置参数不同时，副本交换需要计算不同副本间的交叉能量。
- 施加外电场时，只能使用二面角偏置（`igamd 2`）或关闭 GaMD。计算偏置时用到的势能不包含外电场的贡献，但总势能偏置和双重偏置会连同电场力一起缩放。
- 请设置 `free-energy = no`。炼金自由能计算所需的能量导数和其他 λ 状态下的能量不包含 GaMD 偏置，因此程序会拒绝同时启用这两种方法。

### 二面角偏置包含哪些能量项？

本版本的二面角偏置包括常规周期性二面角（proper dihedral）、Ryckaert–Bellemans/Fourier 二面角和 CMAP 项的能量与力。CPU 和 GPU 采用相同的能量分组定义。对于含 CMAP 项的拓扑，这个定义与 Amber 中只计入常规二面角的分组方式不同，两者的数值不能直接等同。

若不同程序或版本使用了不同的能量分组定义，请勿在它们之间复用 `gamd-restart.dat` 中的统计量。开始生产模拟前，请确认所选定义适用于你的力场和研究方案。

## 常见问题

### 找不到 `gamd.in`

请在包含 `gamd.in` 的目录启动 `mdrun`，或将该文件复制到计划运行的目录。在 MDP 中设置 `gamd = yes` 只会启用 GaMD，不会把 `gamd.in` 嵌入 TPR。

### 新模拟启动时发现已有的 GaMD 文件

每次独立运行都要使用干净的目录。只有在程序能确认已有文件与当前检查点匹配时，才能用这些文件续跑。

### 日志中显示 `CPU reference`

`-update cpu` 会主动选择 CPU 参考模式。若要启用 GPU 常驻模式，请使用[快速上手](#快速上手)中的完整 GPU 命令。

### 模拟结束时还没有进入生产阶段

如果从头训练，最后一个 MD 步号必须大于 `ntcmd + nteb`。计划运行的步数不足以进入第 5 阶段时，程序会给出警告。

### 如何在 CPU 和 GPU 之间切换？

转移训练参数前，请用同一个检查点对比两种配置下的能量和偏置。如果偏置明显改变，应在目标配置下重新训练。

只有一个能量组时，CPU SIMD 内核用双精度累加原子簇和自相互作用的能量贡献；有多个能量组时，各组分别用双精度累加，再合并结果。这也会影响常规 MD。旧版 CPU 模拟中，尤其在使用多个 `energygrps` 或非键计算线程较少时，训练所用能量可能存在偏差。温度耦合组 `tc-grps` 不决定能量的累加方式。

### 检查点与 GaMD 快照的步号不匹配

请确认 GROMACS 的 `.cpt`、`gamd-restart.dat` 和 `gamd-restart-prev.dat` 来自同一次模拟。不要混用不同副本或不同生产段的重启文件。

## 引用、许可与支持

在研究中使用本软件时，请同时引用 GROMACS 和 GaMD 方法。GaMD 的原始论文为：

- Miao, Y.; Feher, V. A.; McCammon, J. A. *Gaussian Accelerated Molecular
  Dynamics: Unconstrained Enhanced Sampling and Free Energy Calculation.*
  Journal of Chemical Theory and Computation (2015).
  [DOI: 10.1021/acs.jctc.5b00436](https://doi.org/10.1021/acs.jctc.5b00436)

本衍生版本依据 GNU 宽通用公共许可证（LGPL）2.1 或更高版本分发，详见 [`COPYING`](COPYING) 和 [`AUTHORS`](AUTHORS)。

如有使用问题或需要报告本版本的缺陷，请在 [GitHub Issues](https://github.com/math-diff/gromacs-gamd/issues) 提交。

作者邮箱：yuefeng_yang@mail.ustc.edu.cn

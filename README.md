# Gemma 4 SWE Agent

竞赛：Google - The Gemma 4 Developer Agent。本仓库保留可复现的声明式 agent、原生 BF16 LoRA 训练脚本、24 次提交账本和测量结论。

最终私榜 **1,285 / 7,238**，结算分 **0.15**。单次提交里私榜最高的是 `v15` 的 **0.18**。官方结算取两份入选提交中较高的私榜分；0.15 说明 0.18 那一份没有被选入。

竞赛任务原文、标准补丁、仓库快照、模型权重和 LoRA 权重都不在本仓库里。Gemma 权重另有使用条款，本仓库的 MIT 许可不覆盖它们。

## 1. 约束

评分在完全断网的双容器里进行。单题沙箱 4 GiB 内存、2 vCPU。整轮墙钟 12 小时，约 120 道隐藏题顺序执行，公榜大约 58 题、私榜大约 62 题。每天只能提交一次，最终选择两份，取较高的私榜分，分数保留两位小数。

空 diff 得 0。评分器用自己的测试，不看选手本地测试是否通过。图检索工具只在预计算图存在时有数据，隐藏仓库上没有这些图。

## 2. 四层配置

```mermaid
flowchart TB
  subgraph bundle [一次提交]
    agent["agent.yaml<br/>模型、工具、子 agent、adapter"]
    prompt["prompts/system.md<br/>步骤与停止条件"]
    sampling["configs/sampling.yaml<br/>温度、长度、thinking"]
    budget["eval_config.yaml<br/>时间、轮次、工具次数"]
  end
  agent --> prompt
  agent --> sampling
  budget --> harness["评分器：单题沙箱，最后看 git diff"]
  agent --> harness
```

`agent.yaml` 决定谁在行动。`system.md` 只约束步骤，不改变工具是否存在。`sampling.yaml` 只影响解码。`eval_config.yaml` 是硬预算，提示词里的数字必须和它对齐，否则模型会按更小的那个自我限制。

五个保留版本都是这一结构。`v14` 在根 agent 上挂了一个只读子 agent。`v21` 在 `model:` 下多了一行 `adapter: main_lora`。其余版本是单 agent、九个工具、无 adapter。

## 3. 二十四轮

定位和通过不是同一个瓶颈。在留出的 rich 题上，未训练的 31B 基座做单轮文件定位是 **16/24（67%）**。竞赛解决率对应公榜 0.15–0.18，大约 **15–18%**。差的是改对并通过隐藏测试，不是找不到文件。

同一份 `v7` 字节提交了三次，公榜依次是 **0.18 / 0.15 / 0.13**。公榜半场大约 58 题，0.05 大约是 3 题，落在重复提交的噪声里。按公榜最高分保留 `v7`（公榜 0.18，私榜 0.15）和 `v9`（公榜 0.18，私榜 0.10），没有保留私榜最高的 `v15`（公榜 0.17，私榜 0.18）。结算因此是 0.15，不是 0.18。

`evaluation/ledger.csv` 是全部 24 行。`python evaluation/analyze_ledger.py` 复现上面的计数。

## 4. 原生 BF16 LoRA

竞赛镜像是 Python 3.13、CUDA 13，没有可用的 bitsandbytes。训练脚本不用量化库：显式设备图 **12/17/16/15**（共 60 层），query 方向 2048 token 的分块 SDPA，真实 tokenizer 长度超过 6500 的样本丢弃，导出 **820** 个 `.weight` 键。

4×L4 上 232 步没有 OOM。日志里 `peak_mib` 的最大值是 **21534.7 MiB（21.03 GiB）**，出现在第 80 步的第二张卡。

训练样本来自外部 SWE-smith 轨迹，不是竞赛题。配额选样之后的 232 条里，`submit_patch` 只有 **1** 条。挂上这个 adapter 的 `v21` 私榜 **0.03**（公榜 0.05）。`v20` 同样的 adapter、7 分钟预算，整轮超时，没有分数。同提示词、不挂 adapter 的 `v22` 在 6 分钟预算下公榜 0.17、私榜 0.12，没有超时。掉分来自这份外部数据上的动作分布，不来自「6 分钟一定超时」。

## 5. 本地能跑什么

| 命令 | 环境 |
|---|---|
| `python evaluation/analyze_ledger.py` | 标准库即可 |
| `python tools/build_zip.py agents/v07_short --out <临时文件>` | 标准库即可。连续打两次，SHA256 应相同 |
| `python tools/compile_check.py` | 需要已安装的 `adk_submission`。默认编译四个无 adapter 版本 |
| `python training/clean_swe_traj.py --help` | 清洗外部轨迹。需要 pyarrow 和网络或本地 parquet 缓存。不读取竞赛数据 |
| `python training/train_bf16_lora.py --help` | 需要 4 张 GPU 和 Gemma 31B 权重。本机没有这份权重时不要跑 `main` |

输入路径用参数或环境变量：`GEMMA4_TURNS`、`GEMMA4_MODEL`、`GEMMA4_WHEELHOUSE`、`GEMMA4_OUTPUT`、`GEMMA4_BUNDLE_TEMPLATE`、`GEMMA4_SYSTEM_PROMPT`、`GEMMA4_CLEAN_OUT`、`GEMMA4_CLEAN_CACHE`。不传时，训练脚本才回退到平台默认的 `/kaggle/input` 搜索。

## 布局

```text
agents/       五个里程碑。差异见 agents/VERSIONS.md
training/     BF16 LoRA 与轨迹清洗
evaluation/   账本、补丁路径计数、统计脚本
tools/        确定性 zip 与编译检查
docs/         架构、测量、负迁移
```

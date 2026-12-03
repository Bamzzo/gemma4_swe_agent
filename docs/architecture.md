# 架构

评分器只接受一个目录：若干 YAML 和一份提示词，加上可选的 adapter 权重。运行时没有自定义 Python 策略。能改的就是这四层，以及要不要加子 agent 或 adapter。

## 职责

| 文件 | 管什么 | 不管什么 |
|---|---|---|
| `agent.yaml` | 模型别名、工具列表、子 agent、`adapter` | 采样数值、时间预算 |
| `prompts/system.md` | 先读什么、何时必须改、何时提交 | 工具是否真的存在 |
| `configs/sampling.yaml` | 温度、top_p、输出长度、thinking | 评测超时 |
| `eval_config.yaml` | `timeout_seconds`、`max_tool_calls`、`max_time_minutes`、`max_turns` | 提示词文字 |

工具列表在父本里是九个：`run_command`、`read_file`、`edit_file`、`write_file`、`get_status`、`submit_patch`，以及三个图工具。隐藏题没有预计算图，提示词明确禁止调用那三个。`submit_patch` 和 `get_status` 不计入工具预算。`read_file` 最多 150 行或 10,000 字符。

模型别名固定为 `gemma-4-31b-it-qat-w4a16-ct`。adapter 不是换模型，是在同一行下面加 `adapter: main_lora`，权重放在 `adapters/main_lora/`。

## 单 agent 与子 agent

`v14` 把定位拆出去：根 agent 通过 `agent_tool` 调用 `code_analyzer`，`skip_summarization: true`，子 agent 只有 `run_command` 和 `read_file`。动机是减少根 agent 的搜索回合。

结果是公榜 0.13、私榜 0.15。私榜和 `v7` 的 0.15 相同，公榜更低。定位探针已经说明基座在 16/24 的留出题上能点中文件。再加一个只读 agent 没有改变「改对代码」这个缺口，还多了一次模型往返。

因此保留的其余版本都回到单 agent。长提示词（`v19`）把调用计划写进 `system.md`，而不是写进第二套 YAML。

## 预算对齐

`v15` 把 `max_tool_calls` 调到 40 时，提示词第一段的「28 tool calls」必须一起改。只改 YAML，模型仍会在 28 次时停止，实验等于没做。`v21` 把分钟数写成 6，提示词里的 HARD LIMITS 也是 6。`v19` 的提示词和 YAML 都是 8 分钟。

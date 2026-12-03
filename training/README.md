# 训练与清洗

两份脚本都不包含权重，也不读取竞赛任务。

## 原生 BF16

`train_bf16_lora.py` 在 4 张 GPU 上做全精度 BF16 LoRA，不使用 bitsandbytes，也不使用 vLLM。

设备图是 **12/17/16/15**。第 0 张卡同时放嵌入、输出头和非层模块，所以只放层 0–11。层 12–28、29–44、45–59 分别放在另外三张卡上。脚本会断言没有模块落在 CPU 或磁盘上。

注意力在 query 长度超过 2048 时按 query 分块，沿序列维拼接。梯度检查点 `use_reentrant=False`，`use_cache=False`。分配器预热被跳过：这张镜像上它会报无效设备号。

样本用真实 Gemma tokenizer 计数。提示加目标超过 **6500** token 就丢弃。字符除以 4 的估计只用于清洗阶段，不用于这次截断。

LoRA 只包语言解码器里的 `q/k/v/o` 和 `gate/up/down`，r=16，alpha=32，dropout 0.05。导出键必须正好 **820** 个，形式是：

`base_model.model.model.language_model.layers.{i}.{block}.{proj}.lora_{A|B}.weight`

那次运行：1600 条清洗样本里 291 条不超过 6500 token；配额再往下取，得到 **232** 条（edit 61、run 100、read 70、submit 1）。232 步约 158 分钟。第 20 步平均 loss 1.3806，最后一步 0.23。`peak_mib` 最高 **21534.7**（21.03 GiB），没有 OOM。

```text
python train_bf16_lora.py --data turns.jsonl --model /path/to/gemma --output ./outputs
```

可选 `--bundle-template agents/v21_lora`：把导出的 adapter 拷进模板并调用 `compile_submission`。不传就只导出。默认输出目录是 `/kaggle/working`，可用 `GEMMA4_OUTPUT` 改掉。权重文件被 `.gitignore` 挡住。

公开的参考实现是 Scott Weeden 的 Kaggle 数据集 *Gemma 4 Developer Agent: tool-use LoRA kit*（配套笔记本 `gemma-4-developer-agent-tool-lora-writeup`）。那套配方依赖 bitsandbytes。本目录的设备切分、分块注意力、6500 截断和 820 键导出是针对无 bitsandbytes 镜像重写的，没有把那套源码放进仓库。

## 轨迹清洗

`clean_swe_traj.py` 读取公开的 SWE-bench/SWE-smith 工具轨迹（MIT），丢掉 fastapi、rich、requests、httpx，把动作改写成评分器的工具格式。

- 默认：筛轨迹并写出 turn 样本
- `--turns-clean`：第二遍，只保留可监督的工具回合
- `--turns-v2`：在第二遍上折叠历史。system、user 和最后两轮工具输出保持原样；更早的工具输出超过 600 字符时保留头尾各 300 字符

系统提示词默认用本仓库的 `agents/v19_lineage/prompts/system.md`，也就是长提示词那一版。用 `--system-prompt` 或 `GEMMA4_SYSTEM_PROMPT` 替换。输出目录默认 `training/out/`，已在 `.gitignore` 里。

v2 折叠之后，估计长度不超过 6500 的池子里有 566 条 `submit_patch`。这个池子上传过，没有拿去训练。训过的是折叠前的配额样本，其中 `submit_patch` 为 1/232。

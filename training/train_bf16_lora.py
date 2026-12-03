"""Full native bf16 LoRA run for Gemma 4 31B on 4x L4. No bitsandbytes. No contest submit."""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

T0 = time.time()


def log(*parts):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *parts, flush=True)


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return Path(hits[0]) if hits else None


def install_wheels(wheelhouse: Path) -> None:
    """Install only the offline packages this probe imports. Leave the image tokenizers/torch pair alone."""
    allow = (
        "adk_submission-",
        "adk-submission-",
        "adk_eval_core-",
        "adk-eval-core-",
        "loguru-",
        "compressed_tensors-",
        "compressed-tensors-",
        "safetensors-",
        "transformers-5.13",
        "tokenizers-0.22",
    )
    chosen = []
    for path in sorted(wheelhouse.glob("*.whl")):
        name = path.name.lower()
        if "cp312" in name or "cp311" in name or "cp310-cp310" in name:
            continue
        if not name.startswith(allow):
            continue
        chosen.append(str(path))
    if not chosen:
        log("no compatible wheels")
        return
    log("install wheels", len(chosen))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *chosen],
        check=False,
    )


def fmt_arg(value):
    if isinstance(value, str):
        return '<|"|>' + value + '<|"|>'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{fmt_arg(value[key])}" for key in sorted(value)) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(fmt_arg(item) for item in value) + "]"
    return str(value)


def target_text(message):
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = (message.get("content") or "").strip()
    calls = message.get("tool_calls") or []
    if not calls:
        return content + "<turn|>"
    text = ""
    if reasoning:
        text += "<|channel>thought\n" + reasoning.strip() + "\n<channel|>"
    text += content
    for call in calls:
        args = call["function"]["arguments"]
        body = ",".join(f"{key}:{fmt_arg(args[key])}" for key in sorted(args))
        text += "<|tool_call>call:" + call["function"]["name"] + "{" + body + "}<tool_call|>"
    return text + "<|tool_response>"


def explicit_device_map(model_cls, config):
    """GPU 0: non-layer modules plus layers 0-11. GPU 1: 12-28. GPU 2: 29-44. GPU 3: 45-59."""
    from accelerate import init_empty_weights
    import torch

    with init_empty_weights():
        shell = model_cls.from_config(config, dtype=torch.bfloat16)
    groups = {}
    for name, _module in shell.named_modules():
        parts = name.split(".")
        if "layers" not in parts:
            continue
        at = len(parts) - 2
        if parts[at] != "layers" or not parts[at + 1].isdigit():
            continue
        if any(tok in parts for tok in ("vision_tower", "audio_tower", "vision_model", "audio_model")):
            continue
        parent = ".".join(parts[:at])
        groups.setdefault(parent, []).append((int(parts[at + 1]), name))
    if not groups:
        raise RuntimeError("adk explicit device map found no decoder layers")
    preferred = [key for key in groups if key.split(".")[-1] == "language_model"]
    decoder_key = preferred[0] if preferred else max(groups, key=lambda key: len(groups[key]))
    layers = sorted(groups[decoder_key])
    if len(layers) != 60:
        raise RuntimeError("expected 60 decoder layers, saw %s" % len(layers))
    spans = ((0, 12, 0), (12, 29, 1), (29, 45, 2), (45, 60, 3))
    explicit = {}
    for start, end, gpu in spans:
        for _idx, name in layers[start:end]:
            explicit[name] = gpu
    layer_names = [name for _idx, name in layers]
    owned = list(shell.named_parameters()) + list(shell.named_buffers())
    for pname, _param in owned:
        if any(pname == layer or pname.startswith(layer + ".") for layer in layer_names):
            continue
        module_name = pname.rsplit(".", 1)[0]
        if not module_name:
            continue
        if any(
            module_name == layer or module_name.startswith(layer + ".") or layer.startswith(module_name + ".")
            for layer in layer_names
        ):
            continue
        explicit[module_name] = 0
    del shell
    log("adk_explicit_layers", len(layers), "split", "12/17/16/15")
    return explicit


def assert_cuda_only(model):
    devices = set()
    for target in getattr(model, "hf_device_map", {}).values():
        if isinstance(target, int):
            devices.add(target)
        elif str(target).isdigit():
            devices.add(int(target))
        elif str(target).startswith("cuda:"):
            devices.add(int(str(target).split(":")[1]))
        else:
            devices.add(str(target))
    if not devices <= {0, 1, 2, 3}:
        raise RuntimeError("adk device map left non-gpu modules: %s" % sorted(devices, key=str))
    counts = {}
    for target in model.hf_device_map.values():
        key = str(target)
        counts[key] = counts.get(key, 0) + 1
    log("adk_device_map", counts)


def register_chunked_attention():
    import torch
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def chunked_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        q_len, kv_len = query.shape[2], key.shape[2]
        if q_len <= 2048:
            return sdpa_attention_forward(
                module, query, key, value, attention_mask,
                dropout=dropout, scaling=scaling, is_causal=is_causal, **kw,
            )
        outs = []
        for start in range(0, q_len, 2048):
            end = min(q_len, start + 2048)
            if attention_mask is not None:
                mask = attention_mask[:, :, start:end, :]
            else:
                qi = torch.arange(start, end, device=query.device)[:, None] + (kv_len - q_len)
                mask = (torch.arange(kv_len, device=query.device)[None, :] <= qi)[None, None]

            def run(q, k, v, mm):
                return sdpa_attention_forward(
                    module, q, k, v, mm, dropout=dropout, scaling=scaling, is_causal=False, **kw,
                )[0]

            piece = query[:, :, start:end]
            if torch.is_grad_enabled():
                outs.append(torch.utils.checkpoint.checkpoint(run, piece, key, value, mask, use_reentrant=False))
            else:
                outs.append(run(piece, key, value, mask))
        return torch.cat(outs, dim=1), None

    AttentionInterface.register("chunked_sdpa", chunked_sdpa)
    AttentionMaskInterface.register("chunked_sdpa", sdpa_mask)


TARGET = re.compile(
    r"(^|\.)language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
)


def attach_lora(model):
    """r=16, alpha=32, dropout 0.05 on language self_attn and mlp projections only."""
    import torch
    from torch import nn

    class _LoraLinear(nn.Module):
        def __init__(self, base, rank, alpha, dropout):
            super().__init__()
            self.base = base
            self.scaling = alpha / rank
            self.dropout = nn.Dropout(dropout)
            device = base.weight.device
            in_features = int(base.weight.shape[1])
            out_features = int(base.weight.shape[0])
            lora_a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
            lora_b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
            nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
            self.lora_A = nn.ParameterDict({"default": lora_a})
            self.lora_B = nn.ParameterDict({"default": lora_b})
            for param in self.base.parameters():
                param.requires_grad_(False)

        def forward(self, inputs, *args, **kwargs):
            result = self.base(inputs, *args, **kwargs)
            hidden = self.dropout(inputs.float())
            update = (hidden @ self.lora_A["default"].transpose(0, 1) @ self.lora_B["default"].transpose(0, 1))
            update = update * self.scaling
            return result + update.to(dtype=result.dtype)

    wrapped = 0
    for name, module in list(model.named_modules()):
        if not TARGET.search(name):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2:
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, _LoraLinear(module, 16, 32, 0.05))
        wrapped += 1
    log("LoRA-wrapped projections", wrapped)
    if wrapped < 300:
        raise RuntimeError("too few language projections wrapped: %s" % wrapped)
    return wrapped


def export_adapter(model, dest: Path):
    import torch
    from safetensors.torch import save_file

    key_re = re.compile(
        r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_(A|B)(?:\.default)?(?:\.weight)?$"
    )
    out = {}
    for name, param in model.named_parameters():
        if "lora_" not in name or not param.requires_grad:
            continue
        match = key_re.search(name)
        if not match:
            raise RuntimeError("unexpected lora key %s" % name)
        mapped = (
            f"base_model.model.model.language_model.layers.{match[1]}.{match[2]}.{match[3]}.lora_{match[4]}.weight"
        )
        out[mapped] = param.detach().to(torch.bfloat16).cpu().contiguous()
    bad = [
        key for key in out
        if not key.endswith(".weight") or not key.startswith("base_model.model.model.language_model.layers.")
    ]
    if len(out) != 820 or bad:
        raise RuntimeError("adapter key check failed tensors=%s bad=%s" % (len(out), len(bad)))
    print("KEYCHECK", len(out), "ok", flush=True)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    save_file(out, str(dest / "adapter_model.safetensors"), metadata={"format": "pt"})
    modules = sorted({re.search(r"\.(\w+_proj)\.", key)[1] for key in out})
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "google/gemma-4-31b-it-qat-w4a16-ct",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "use_dora": False,
        "use_rslora": False,
        "modules_to_save": None,
        "target_modules": modules,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "revision": None,
    }
    (dest / "adapter_config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8", newline="\n")
    size = (dest / "adapter_model.safetensors").stat().st_size
    log("ADAPTER_TENSORS", len(out), "ADAPTER_BYTES", size, "ADAPTER_MIB", round(size / 2**20, 1))
    print("ADAPTER_BYTES", size, flush=True)
    print("ADAPTER_TENSORS", len(out), flush=True)
    return size


def materialize_bundle(adapter_dir: Path, template: Path, root: Path) -> None:
    """Copy a declarative bundle and attach the exported adapter. No embedded payload."""
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(template, root)
    agent_path = root / "agent.yaml"
    agent = agent_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    needle = "model: gemma-4-31b-it-qat-w4a16-ct\n"
    if "adapter:" not in agent:
        agent = agent.replace(needle, needle + "adapter: main_lora\n", 1)
    agent_path.write_bytes(agent.encode("utf-8"))
    target = root / "adapters" / "main_lora"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter_dir / "adapter_model.safetensors", target / "adapter_model.safetensors")
    shutil.copy2(adapter_dir / "adapter_config.json", target / "adapter_config.json")


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Native BF16 LoRA for Gemma 4 31B on 4 GPUs. No bitsandbytes."
    )
    parser.add_argument("--data", default=os.environ.get("GEMMA4_TURNS", ""))
    parser.add_argument("--model", default=os.environ.get("GEMMA4_MODEL", ""))
    parser.add_argument("--wheelhouse", default=os.environ.get("GEMMA4_WHEELHOUSE", ""))
    parser.add_argument("--output", default=os.environ.get("GEMMA4_OUTPUT", "/kaggle/working"))
    parser.add_argument("--bundle-template", default=os.environ.get("GEMMA4_BUNDLE_TEMPLATE", ""))
    return parser.parse_args()


def compile_bundle(root: Path) -> int:
    from adk_submission import (
        GenerationConstraints,
        ModelRegistry,
        NumericRange,
        SubmissionLimits,
        compile_submission,
    )

    limits = SubmissionLimits(
        max_total_size_bytes=3 * 1024 * 1024 * 1024,
        max_yaml_size_bytes=50 * 1024 * 1024,
        max_skill_size_bytes=50 * 1024 * 1024,
        max_file_count=10_000,
        max_yaml_files=1_000,
        max_instruction_chars=1_000_000,
        max_total_instruction_chars=10_000_000,
        max_agents=500,
        max_sub_agent_depth=50,
        max_skills=1_000,
        max_loop_iterations=500,
        allowed_file_extensions=frozenset({".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}),
        adapter_extensions=frozenset({".safetensors"}),
    )
    generation = GenerationConstraints(
        allowed_fields=None,
        max_output_tokens=NumericRange(1, 32768),
        thinking_budget=NumericRange(0, 32768),
        defaults={"max_output_tokens": 16384, "thinking_config": {"thinking_budget": 4096}},
    )
    names = (
        "run_command", "read_file", "edit_file", "write_file", "get_status",
        "submit_patch", "get_code_neighbors", "search_similar_code", "get_code_subgraph",
    )

    def tool(name):
        def _fn(*_args, **_kwargs):
            return None
        _fn.__name__ = name
        return _fn

    models = ModelRegistry()
    models.register("gemma-4-31b-it-qat-w4a16-ct", "gemma-4-31b-it-qat-w4a16-ct")
    agent = compile_submission(
        submission_dir=root,
        tool_registry={name: tool(name) for name in names},
        model_registry=models,
        limits=limits,
        generation_constraints=generation,
    )
    log("COMPILE", type(agent).__name__, "name", agent.name, "adapter", getattr(agent, "model", None))
    return 0


QUOTAS = (("edit_file", 260), ("run_command", 100), ("read_file", 70), ("submit_patch", 50))
MAX_REAL_TOKENS = 6500
SAMPLE_SEED = 42
ACCUM_STEPS = 8
LOG_EVERY = 20


def select_turns(rows, tokenizer):
    """Keep real token length <= 6500, then round-robin by repo up to the tool quotas."""
    from collections import defaultdict
    import random

    measured = []
    over = 0
    for row in rows:
        prompt_ids, target_ids = render_sample(tokenizer, row)
        total = len(prompt_ids) + len(target_ids)
        if total > MAX_REAL_TOKENS:
            over += 1
            continue
        measured.append((row, prompt_ids, target_ids, total))
    log("token_filter", "kept", len(measured), "over_6500", over, "rows", len(rows))
    rng = random.Random(SAMPLE_SEED)
    chosen = []
    for tool, quota in QUOTAS:
        pool = [item for item in measured if item[0]["tool"] == tool]
        by_repo = defaultdict(list)
        for item in pool:
            by_repo[item[0].get("repo") or item[0]["instance_id"]].append(item)
        repos = sorted(by_repo)
        rng.shuffle(repos)
        for repo in repos:
            rng.shuffle(by_repo[repo])
        picked = []
        while len(picked) < quota and any(by_repo[repo] for repo in repos):
            for repo in repos:
                if len(picked) >= quota:
                    break
                bucket = by_repo[repo]
                if bucket:
                    picked.append(bucket.pop())
        log(
            "quota", tool, "wanted", quota, "available", len(pool),
            "took", len(picked), "repos", len({item[0].get("repo") for item in picked}),
        )
        chosen.extend(picked)
    rng.shuffle(chosen)
    log("selected", len(chosen), "repos", len({item[0].get("repo") for item in chosen}))
    return chosen


def render_sample(tokenizer, row):
    prompt = tokenizer.apply_chat_template(
        row["messages"],
        tools=row.get("tools"),
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=True,
    )
    target = target_text(row["target"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    return prompt_ids, target_ids


def locate_text_stack(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    candidates = []
    if hasattr(base, "language_model"):
        candidates.append(base.language_model)
    inner = getattr(base, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        candidates.append(inner.language_model)
    if not candidates:
        raise RuntimeError("no language_model on %s" % type(base).__name__)
    decoder = candidates[0]
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else base.lm_head
    config = base.config.get_text_config() if hasattr(base.config, "get_text_config") else base.config
    softcap = getattr(config, "final_logit_softcapping", None)
    log("decoder", type(decoder).__name__, "head", type(head).__name__, "softcap", softcap)
    return decoder, head, softcap


def relax_tokenizers_pin() -> None:
    """transformers 5.13 rejects tokenizers 0.23 before the package finishes importing."""
    import importlib.machinery
    import importlib.util

    spec = importlib.machinery.PathFinder.find_spec("transformers")
    if spec is None or not spec.origin:
        return
    versions_path = Path(spec.origin).parent / "utils" / "versions.py"
    if not versions_path.is_file():
        return
    mod_spec = importlib.util.spec_from_file_location("transformers.utils.versions", versions_path)
    if mod_spec is None or mod_spec.loader is None:
        return
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    original = module.require_version

    def relaxed(requirement, hint=None):
        if str(requirement).startswith("tokenizers"):
            log("tokenizers pin relaxed", requirement)
            return None
        return original(requirement, hint)

    module.require_version = relaxed
    module.require_version_core = lambda requirement: relaxed(requirement)
    sys.modules["transformers.utils.versions"] = module


def main():
    import torch

    args = parse_args()
    out_root = Path(args.output)
    wheelhouse = Path(args.wheelhouse) if args.wheelhouse else find_one(
        "/kaggle/input/**/gemma-4-developer-agent-wheelhouse"
    )
    if wheelhouse and wheelhouse.is_dir():
        install_wheels(wheelhouse)
    elif wheelhouse and wheelhouse.is_file():
        install_wheels(wheelhouse.parent)
    data = Path(args.data) if args.data else find_one("/kaggle/input/**/turns_clean.jsonl")
    if args.model:
        model_dir = Path(args.model)
        if model_dir.is_file():
            model_dir = model_dir.parent
    else:
        model_dir = find_one("/kaggle/input/**/gemma-4-31b-it-qat-q4_0-unquantized/**/config.json")
        if model_dir:
            model_dir = model_dir.parent
    log("data", data, "model", model_dir, "wheelhouse", wheelhouse)
    if data is None or model_dir is None:
        raise SystemExit("missing dataset or model mount")

    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line.strip()]
    log("cuda_count", torch.cuda.device_count())
    for gpu in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(gpu)
        log("gpu", gpu, props.name, "mib", round(props.total_memory / 2**20))
    if torch.cuda.device_count() != 4:
        raise SystemExit("expected 4 CUDA devices, saw %s" % torch.cuda.device_count())

    relax_tokenizers_pin()
    from transformers import AutoConfig, AutoModelForMultimodalLM, AutoTokenizer

    try:
        register_chunked_attention()
        attn_impl = "chunked_sdpa"
    except Exception as exc:
        log("chunked attention unavailable", type(exc).__name__, exc)
        attn_impl = "sdpa"
    log("attention", attn_impl)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    template = model_dir / "chat_template.jinja"
    if template.exists():
        tokenizer.chat_template = template.read_text(encoding="utf-8")
    chosen = select_turns(rows, tokenizer)
    if not chosen:
        raise SystemExit("no turns at or under 6500 real tokens")
    rendered = [(row, prompt_ids, target_ids) for row, prompt_ids, target_ids, _total in chosen]
    if len(rendered) != 480:
        log("SELECT_SHORT", len(rendered), "wanted", 480)
    else:
        log("SELECT_OK", 480)

    import transformers.modeling_utils as modeling_utils

    def _warmup(model, expanded_device_map, hf_quantizer=None):
        log("allocator warmup skipped", len(expanded_device_map or {}))
        return None

    modeling_utils.caching_allocator_warmup = _warmup
    config = AutoConfig.from_pretrained(str(model_dir))
    device_map = explicit_device_map(AutoModelForMultimodalLM, config)
    log("map_devices", sorted(set(device_map.values())), "entries", len(device_map))
    started = time.time()
    model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map=device_map,
        attn_implementation=attn_impl,
    )
    log(f"loaded in {time.time() - started:.0f}s")
    assert_cuda_only(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)
    wrapped = attach_lora(model)
    model.train()
    decoder, lm_head, softcap = locate_text_stack(model)

    def head(hidden):
        logits = lm_head(hidden.to(lm_head.weight.device)).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def decode(**kwargs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return decoder(**kwargs)

    def sample_loss(prompt_ids, target_ids):
        ids = prompt_ids + target_ids
        hidden = decode(input_ids=torch.tensor(ids, device=model.get_input_embeddings().weight.device)[None]).last_hidden_state[0]
        token_ids = torch.tensor(ids, device=hidden.device)
        positions = torch.arange(len(prompt_ids) - 1, len(ids) - 1, device=hidden.device)
        total = 0.0
        for start in range(0, len(positions), 512):
            chunk = positions[start:start + 512]
            total = total + torch.utils.checkpoint.checkpoint(
                lambda hh, tt: torch.nn.functional.cross_entropy(
                    head(hh), tt.to(lm_head.weight.device), reduction="sum",
                ),
                hidden[chunk],
                token_ids[chunk + 1],
                use_reentrant=False,
            )
        return total / max(len(positions), 1)

    params = [param for param in model.parameters() if param.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    log("trainable", sum(param.numel() for param in params), "wrapped", wrapped, "samples", len(rendered))
    opt.zero_grad(set_to_none=True)
    opt_steps_total = (len(rendered) + ACCUM_STEPS - 1) // ACCUM_STEPS
    export_at = {len(rendered) // 2, len(rendered)}
    if 240 < len(rendered):
        export_at.add(240)
    log("opt_steps", opt_steps_total, "export_at", sorted(export_at))
    window = []
    opt_step = 0
    train_started = time.time()

    def apply_lr(step_index):
        import math
        warmup = 3
        if step_index < warmup:
            lr = 1e-4 * (step_index + 1) / warmup
        else:
            progress = (step_index - warmup) / max(1, opt_steps_total - warmup)
            lr = 1e-4 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        for group in opt.param_groups:
            group["lr"] = lr
        return lr

    def export_now(tag, dest):
        export_adapter(model, dest)
        log("exported", tag, dest)

    for index, (row, prompt_ids, target_ids) in enumerate(rendered, start=1):
        loss = sample_loss(prompt_ids, target_ids)
        window.append(float(loss.detach()))
        (loss / ACCUM_STEPS).backward()
        if index % ACCUM_STEPS == 0 or index == len(rendered):
            apply_lr(opt_step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1
        if index % LOG_EVERY == 0 or index == len(rendered):
            elapsed = time.time() - train_started
            eta = elapsed / index * (len(rendered) - index)
            peaks = [round(torch.cuda.max_memory_allocated(gpu) / 2**20, 1) for gpu in range(torch.cuda.device_count())]
            avg = sum(window) / len(window)
            print(
                "LOG_STEP", index, "loss", round(avg, 4),
                "elapsed_min", round(elapsed / 60, 1),
                "eta_min", round(eta / 60, 1),
                "opt", opt_step,
                "peak_mib", " ".join(str(value) for value in peaks),
                flush=True,
            )
            window.clear()
            for gpu in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(gpu)
        if index in export_at:
            tag = "adapter_step240" if index == 240 else ("adapter_final" if index == len(rendered) else "adapter_step%s" % index)
            if index == len(rendered):
                tag = "adapter_final"
            elif index == 240:
                tag = "adapter_step240"
            export_now(tag, out_root / tag)

    final_dir = out_root / "adapter_final"
    if not (final_dir / "adapter_model.safetensors").exists():
        export_now("adapter_final", final_dir)
    if args.bundle_template:
        bundle = out_root / "submission_bundle"
        materialize_bundle(final_dir, Path(args.bundle_template), bundle)
        try:
            compile_bundle(bundle)
            print("COMPILE_RC 0", flush=True)
        except Exception as exc:
            log("compile failed", type(exc).__name__, exc)
            print("COMPILE_RC 1", flush=True)
            raise
    else:
        log("compile skipped", "pass --bundle-template to attach the adapter and compile")


if __name__ == "__main__":
    main()

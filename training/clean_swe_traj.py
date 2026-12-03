"""Stream public SWE trajectories and rewrite them onto the swegemma tool schema.

Reads SWE-bench/SWE-smith-trajectories (MIT, tool split) one parquet shard at a
time. Keeps resolved Python trajectories from repos other than the four contest
dev repos, with 4-16 assistant tool turns and an estimated context of at most
16384 tokens (characters / 4). Writes trajectories.jsonl and turn-mode
turns.jsonl. Does not train and does not call Kaggle.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def _apply_paths(system: str = "", out: str = "", cache: str = "") -> None:
    global SYSTEM_PATH, OUT, CACHE
    here = Path(__file__).resolve().parent
    repo = here.parent
    default_prompt = repo / "agents" / "v19_lineage" / "prompts" / "system.md"
    SYSTEM_PATH = Path(system or os.environ.get("GEMMA4_SYSTEM_PROMPT", default_prompt))
    OUT = Path(out or os.environ.get("GEMMA4_CLEAN_OUT", here / "out"))
    CACHE = Path(cache or os.environ.get("GEMMA4_CLEAN_CACHE", OUT / "_cache"))


_apply_paths()
REPO = "SWE-bench/SWE-smith-trajectories"
SHARDS = [f"data/tool-{i:05d}-of-00008.parquet" for i in range(8)]
MAX_TRAJ = 450
MAX_TURNS = 3000
MIN_TURNS_PER = 4
MAX_TURNS_PER = 16
MAX_TOKENS = 16384
SEED = 42
CONTEST_REPOS = {"fastapi", "rich", "requests", "httpx"}
NON_PY = {
    ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".rs", ".rb", ".php",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".swift", ".kt", ".scala", ".lua", ".vue",
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file. Optional 1-based inclusive line window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["filepath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact old_string with new_string in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "allow_multiple": {"type": "boolean"},
                },
                "required": ["filepath", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["filepath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run one shell command inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_patch",
            "description": "Submit the current git diff.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "description": "Read remaining budget and patch status.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_code_neighbors",
            "description": "Graph neighbors of a code node.",
            "parameters": {
                "type": "object",
                "properties": {
                    "node": {"type": "string"},
                    "edge_type": {"type": "string"},
                    "max_neighbors": {"type": "integer"},
                },
                "required": ["node"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_similar_code",
            "description": "Embedding search over code nodes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_code_subgraph",
            "description": "Induced subgraph for a list of nodes.",
            "parameters": {
                "type": "object",
                "properties": {"nodes": {"type": "array", "items": {"type": "string"}}},
                "required": ["nodes"],
            },
        },
    },
]
ALLOWED = {item["function"]["name"]: set(item["function"]["parameters"]["properties"]) for item in TOOL_SCHEMAS}
REQUIRED = {item["function"]["name"]: set(item["function"]["parameters"]["required"]) for item in TOOL_SCHEMAS}
PR_RE = re.compile(r"<pr_description>\s*(.*?)\s*</pr_description>", re.S)


def flatten(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or ""))
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return str(content)


def norm_path(path: str) -> str | None:
    text = str(path).replace("\\", "/").strip()
    for prefix in ("/testbed/", "/workspace/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text in {"/testbed", "/workspace", ""}:
        return None
    if text.startswith("/"):
        return None
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return "/".join(parts)


def repo_of(instance_id: str) -> tuple[str, str]:
    head = instance_id.split(".", 1)[0]
    if "__" in head:
        org, name = head.split("__", 1)
        return f"{org}/{name}", name.lower()
    return head, head.lower()


def parse_args(raw):
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def line_window(view_range):
    if view_range is None:
        return {}
    if not isinstance(view_range, list) or len(view_range) < 2:
        return None
    try:
        start, end = int(view_range[0]), int(view_range[1])
    except (TypeError, ValueError):
        return None
    out = {}
    if start > 0:
        out["start_line"] = start
    if end > 0:
        out["end_line"] = end
    if "start_line" in out and "end_line" in out and out["start_line"] > out["end_line"]:
        return None
    return out


def map_call(name: str, args: dict) -> tuple[str, dict] | str:
    name = name or ""
    if name in {"bash", "execute_bash"}:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "empty_command"
        return "run_command", {"command": command}
    if name in {"submit", "finish"}:
        return "submit_patch", {}
    if name != "str_replace_editor":
        return f"unknown_tool:{name}"
    command = args.get("command")
    path = norm_path(args.get("path") or "")
    if path is None:
        return "bad_path"
    if command == "view":
        window = line_window(args.get("view_range"))
        if window is None:
            return "bad_view_range"
        return "read_file", {"filepath": path, **window}
    if command == "str_replace":
        old = args.get("old_str")
        new = args.get("new_str")
        if not isinstance(old, str) or old == "":
            return "empty_old_string"
        if not isinstance(new, str):
            return "bad_new_string"
        return "edit_file", {"filepath": path, "old_string": old, "new_string": new}
    if command == "create":
        text = args.get("file_text")
        if not isinstance(text, str):
            return "bad_file_text"
        return "write_file", {"filepath": path, "content": text}
    return f"unknown_command:{command}"


def ext_of(path: str) -> str:
    leaf = path.rsplit("/", 1)[-1]
    dot = leaf.rfind(".")
    return leaf[dot:].lower() if dot > 0 else ""


def python_ok(paths: list[str]) -> bool:
    if not paths:
        return False
    exts = [ext_of(path) for path in paths]
    py = sum(ext == ".py" for ext in exts)
    other = sum(ext in NON_PY for ext in exts)
    if other and not py:
        return False
    return py > 0 or other == 0


def problem_text(user_text: str) -> str | None:
    match = PR_RE.search(user_text)
    if not match:
        return None
    return match.group(1).strip()


def rewrite_workspace(value):
    """Map SWE-agent's /testbed root onto the contest workspace root."""
    if isinstance(value, str):
        return value.replace("/testbed", "/workspace")
    if isinstance(value, list):
        return [rewrite_workspace(item) for item in value]
    if isinstance(value, dict):
        return {key: rewrite_workspace(item) for key, item in value.items()}
    return value


def is_test_path(path: str) -> bool:
    parts = [part for part in str(path).replace("\\", "/").lower().split("/") if part]
    if not parts:
        return False
    name = parts[-1]
    if "tests" in parts:
        return True
    if name in {"conftest.py", "pytest.ini"}:
        return True
    return name.startswith("test_") or name.endswith("_test.py")


def observation_text(content: str) -> str:
    text = content
    if text.startswith("OBSERVATION:"):
        text = text[len("OBSERVATION:"):].lstrip("\n")
    return text.replace("/testbed/", "").replace("/workspace/", "")


def est_tokens(messages: list[dict], targets: list[dict]) -> int:
    chunks = []
    for message in messages:
        chunks.append(message.get("content") or "")
        chunks.append(message.get("reasoning_content") or "")
        for call in message.get("tool_calls") or []:
            chunks.append(json.dumps(call["function"]["arguments"], ensure_ascii=False))
    for target in targets:
        chunks.append(target.get("content") or "")
        chunks.append(target.get("reasoning_content") or "")
        for call in target.get("tool_calls") or []:
            chunks.append(json.dumps(call["function"]["arguments"], ensure_ascii=False))
    return sum(len(chunk) for chunk in chunks) // 4


def convert_row(row: dict, system: str, max_traj_tokens: int | None = MAX_TOKENS) -> tuple[dict | None, str]:
    if not row.get("resolved"):
        return None, "unresolved"
    instance_id = str(row.get("instance_id") or "")
    repo, repo_name = repo_of(instance_id)
    if repo_name in CONTEST_REPOS:
        return None, "contest_repo"
    raw_messages = row.get("messages")
    if isinstance(raw_messages, str):
        try:
            raw_messages = json.loads(raw_messages)
        except json.JSONDecodeError:
            return None, "bad_messages_json"
    if not isinstance(raw_messages, list):
        return None, "messages_not_list"
    raw_user = ""
    for message in raw_messages:
        if message.get("role") == "user":
            raw_user = flatten(message.get("content"))
            break
    if "<pr_description>" not in raw_user:
        return None, "no_pr_description"
    user = problem_text(raw_user)
    if not user:
        return None, "empty_pr"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    targets = []
    paths = []
    index = 0
    while index < len(raw_messages):
        message = raw_messages[index]
        if message.get("role") != "assistant":
            index += 1
            continue
        raw_calls = message.get("tool_calls") or []
        if not raw_calls:
            index += 1
            continue
        mapped_calls = []
        for offset, call in enumerate(raw_calls):
            function = call.get("function") or {}
            args = parse_args(function.get("arguments"))
            if args is None:
                return None, "bad_arguments_json"
            mapped = map_call(function.get("name") or "", args)
            if isinstance(mapped, str):
                return None, mapped
            tool_name, tool_args = mapped
            if tool_name in {"read_file", "edit_file", "write_file"}:
                paths.append(tool_args["filepath"])
            mapped_calls.append({
                "id": f"call_{len(targets)}_{offset}",
                "type": "function",
                "function": {"name": tool_name, "arguments": tool_args},
            })
        results = []
        cursor = index + 1
        while cursor < len(raw_messages) and raw_messages[cursor].get("role") == "tool":
            results.append(raw_messages[cursor])
            cursor += 1
        if len(results) < len(mapped_calls):
            missing = len(mapped_calls) - len(results)
            terminal = cursor >= len(raw_messages) and missing == 1 and mapped_calls[-1]["function"]["name"] == "submit_patch"
            if not terminal:
                return None, "missing_tool_result"
            results.append({"content": "{\"status\": \"ok\", \"patch_submitted\": true}"})
        thought = flatten(message.get("thought") or message.get("reasoning_content") or message.get("reasoning") or "").strip()
        visible = flatten(message.get("content")).strip()
        if visible == thought:
            visible = ""
        target = {
            "role": "assistant",
            "content": visible,
            "reasoning_content": thought,
            "tool_calls": mapped_calls,
        }
        messages.append({k: v for k, v in target.items()})
        for call, result in zip(mapped_calls, results):
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": observation_text(flatten(result.get("content"))),
            })
        targets.append(target)
        index = cursor
    n_turns = len(targets)
    if n_turns < MIN_TURNS_PER or n_turns > MAX_TURNS_PER:
        return None, "turn_count"
    if not python_ok(paths):
        return None, "not_python"
    tokens = est_tokens(messages, [])
    if tokens <= 0 or (max_traj_tokens is not None and tokens > max_traj_tokens):
        return None, "token_cap"
    item = {
        "instance_id": instance_id,
        "traj_id": str(row.get("traj_id") or ""),
        "repo": repo,
        "resolved": True,
        "source": REPO,
        "license": "mit",
        "n_turns": n_turns,
        "est_tokens": tokens,
        "est_method": "chars/4",
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "targets": targets,
    }
    return rewrite_workspace(item), "kept"


def select(candidates: list[dict]) -> list[dict]:
    by_repo = defaultdict(list)
    for item in candidates:
        by_repo[item["repo"]].append(item)
    rng = random.Random(SEED)
    for bucket in by_repo.values():
        rng.shuffle(bucket)
    repos = list(by_repo)
    rng.shuffle(repos)
    chosen = []
    progressed = True
    while progressed and len(chosen) < MAX_TRAJ:
        progressed = False
        for repo in repos:
            bucket = by_repo[repo]
            if not bucket:
                continue
            chosen.append(bucket.pop())
            progressed = True
            if len(chosen) >= MAX_TRAJ:
                break
    return chosen


def pick_indexes(count: int, names: list[str], cap: int) -> list[int]:
    """Keep the first turn, the first edit, the submit, then spread. Cap is the kit's turn-mode budget."""
    if count <= cap:
        return list(range(count))
    chosen = {0, count - 1}
    for index, name in enumerate(names):
        if name in {"edit_file", "write_file"}:
            chosen.add(index)
            break
    slots = [index for index in range(count) if index not in chosen]
    step = len(slots) / max(1, cap - len(chosen)) if slots else 1
    pos = 0.0
    while len(chosen) < cap and slots and int(pos) < len(slots):
        chosen.add(slots[int(pos)])
        pos += step
    for index in slots:
        if len(chosen) >= cap:
            break
        chosen.add(index)
    return sorted(chosen)[:cap]


def validate_call(call: dict) -> str | None:
    function = call.get("function") or {}
    name = function.get("name")
    args = function.get("arguments")
    if name not in ALLOWED:
        return f"tool:{name}"
    if not isinstance(args, dict):
        return "args_not_object"
    unknown = set(args) - ALLOWED[name]
    if unknown:
        return "extra_arg:" + ",".join(sorted(unknown))
    missing = REQUIRED[name] - set(args)
    if missing:
        return "missing_arg:" + ",".join(sorted(missing))
    if name == "edit_file" and (not isinstance(args.get("old_string"), str) or args["old_string"] == ""):
        return "empty_old_string"
    if name in {"read_file", "edit_file", "write_file"}:
        path = args.get("filepath")
        if not isinstance(path, str) or norm_path(path) != path:
            return "bad_path"
    if name == "run_command" and (not isinstance(args.get("command"), str) or not args["command"].strip()):
        return "empty_command"
    return None


def validate_traj(item: dict, system: str) -> str | None:
    messages = item["messages"]
    if messages[0].get("role") != "system" or messages[0].get("content") != system:
        return "system_mismatch"
    if messages[1].get("role") != "user" or not messages[1].get("content"):
        return "user_missing"
    seen_tools = 0
    index = 2
    while index < len(messages):
        message = messages[index]
        if message.get("role") != "assistant":
            return "expected_assistant"
        for call in message.get("tool_calls") or []:
            reason = validate_call(call)
            if reason:
                return reason
        calls = message.get("tool_calls") or []
        if not calls:
            return "assistant_without_call"
        for offset, call in enumerate(calls):
            result = messages[index + 1 + offset]
            if result.get("role") != "tool" or result.get("tool_call_id") != call["id"]:
                return "tool_result_mismatch"
        seen_tools += 1
        index += 1 + len(calls)
    if seen_tools != item["n_turns"]:
        return "turn_mismatch"
    if not (MIN_TURNS_PER <= seen_tools <= MAX_TURNS_PER):
        return "turn_count"
    if item["est_tokens"] > MAX_TOKENS:
        return "token_cap"
    return None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows]
    text = ("\n".join(lines) + ("\n" if lines else "")).replace("\r\n", "\n")
    path.write_bytes(text.encode("utf-8"))


def preview(item: dict) -> dict:
    short = []
    for message in item["messages"][:8]:
        copy = dict(message)
        content = copy.get("content") or ""
        if len(content) > 500:
            copy["content"] = content[:500] + "...[truncated]"
        short.append(copy)
    return {
        "instance_id": item["instance_id"],
        "repo": item["repo"],
        "n_turns": item["n_turns"],
        "est_tokens": item["est_tokens"],
        "messages_head": short,
    }


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    pos = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[pos]


def download(filename: str) -> Path:
    import os
    import time
    import requests

    for key in list(os.environ):
        if "proxy" in key.lower():
            os.environ.pop(key, None)
    dest = CACHE / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == 0:
        dest.unlink()
    url = f"https://hf-mirror.com/datasets/{REPO}/resolve/main/{filename}"
    last_error = None
    for attempt in range(3):
        try:
            return _download_once(dest, url)
        except (OSError, requests.RequestException, RuntimeError) as exc:
            last_error = exc
            print(f"retry {dest.name} attempt {attempt + 1} {type(exc).__name__}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"download failed {filename}") from last_error


def _download_once(dest: Path, url: str) -> Path:
    import requests

    session = requests.Session()
    session.trust_env = False
    headers = {"User-Agent": "gemma-sft-clean/1"}
    existing = dest.stat().st_size if dest.exists() else 0
    if existing >= 8 and _parquet_magic(dest):
        print(f"cached {dest.name} {existing}", flush=True)
        return dest
    if existing:
        headers["Range"] = f"bytes={existing}-"
    with session.get(url, headers=headers, stream=True, timeout=(30, 60)) as resp:
        if resp.status_code == 416 and existing:
            print(f"cached {dest.name} {existing}", flush=True)
            return dest
        resp.raise_for_status()
        if resp.status_code == 206:
            total = int(resp.headers.get("Content-Range", "/0").rsplit("/", 1)[-1] or 0)
            mode = "ab"
            got = existing
        else:
            total = int(resp.headers.get("Content-Length") or 0)
            mode = "wb"
            got = 0
        with dest.open(mode) as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                got += len(chunk)
                mark = 32 * 1024 * 1024
                if got // mark != (got - len(chunk)) // mark:
                    print(f"download {dest.name} {got}", flush=True)
    if total and dest.stat().st_size != total:
        raise RuntimeError(f"short read {dest.name} {dest.stat().st_size} of {total}")
    if dest.stat().st_size < 8 or not _parquet_magic(dest):
        raise RuntimeError(f"not parquet {dest.name}")
    print(f"saved {dest.name} {dest.stat().st_size}", flush=True)
    return dest


def _parquet_magic(path: Path) -> bool:
    with path.open("rb") as handle:
        head = handle.read(4)
        handle.seek(-4, 2)
        tail = handle.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def iter_rows(path: Path):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    columns = ["messages", "instance_id", "resolved", "traj_id"]
    for batch in parquet.iter_batches(batch_size=32, columns=columns):
        for row in batch.to_pylist():
            yield row


def main() -> None:
    system = SYSTEM_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "\r" in system:
        raise SystemExit("system prompt contains CR")
    reasons = Counter()
    candidates = []
    seen_ids = set()
    shards_read = 0
    for filename in SHARDS:
        if len(candidates) >= 500:
            break
        try:
            path = download(filename)
        except RuntimeError as exc:
            print(f"skip {filename} {exc}", flush=True)
            continue
        shards_read += 1
        print(f"shard {filename} bytes {path.stat().st_size}", flush=True)
        for row in iter_rows(path):
            item, reason = convert_row(row, system)
            reasons[reason] += 1
            if item is None:
                continue
            if item["instance_id"] in seen_ids:
                reasons["duplicate_instance"] += 1
                continue
            seen_ids.add(item["instance_id"])
            candidates.append(item)
        print(f"candidates {len(candidates)}", flush=True)
    chosen = select(candidates)
    failures = Counter()
    for item in chosen:
        reason = validate_traj(item, system)
        if reason:
            failures[reason] += 1
    if failures:
        raise SystemExit(f"validation failed {failures}")
    traj_rows = []
    turn_rows = []
    per_cap = max(4, min(8, 2800 // max(1, len(chosen))))
    for item in chosen:
        history = item["messages"]
        names = [target["tool_calls"][0]["function"]["name"] for target in item["targets"]]
        keep = set(pick_indexes(item["n_turns"], names, per_cap))
        cursor = 2
        for turn, target in enumerate(item["targets"]):
            if turn in keep:
                prompt = history[:cursor]
                turn_rows.append({
                    "instance_id": item["instance_id"],
                    "repo": item["repo"],
                    "turn": turn,
                    "n_turns": item["n_turns"],
                    "tool": target["tool_calls"][0]["function"]["name"],
                    "est_tokens": est_tokens(prompt, [target]),
                    "messages": prompt,
                    "target": target,
                    "tools": TOOL_SCHEMAS,
                })
            cursor += 1 + len(target["tool_calls"])
        public = {k: v for k, v in item.items() if k != "targets"}
        traj_rows.append(public)
    write_jsonl(OUT / "trajectories.jsonl", traj_rows)
    write_jsonl(OUT / "turns.jsonl", turn_rows)
    tokens = [row["est_tokens"] for row in traj_rows]
    tool_mix = Counter(row["tool"] for row in turn_rows)
    stats = {
        "source": REPO,
        "license": "mit",
        "split": "tool",
        "shards_read": shards_read,
        "candidates_passing_filters": len(candidates),
        "trajectories": len(traj_rows),
        "turn_samples": len(turn_rows),
        "repos": len({row["repo"] for row in traj_rows}),
        "est_method": "chars/4",
        "token_p50": percentile(tokens, 0.50),
        "token_p95": percentile(tokens, 0.95),
        "token_min": min(tokens) if tokens else 0,
        "token_max": max(tokens) if tokens else 0,
        "turns_p50": percentile([row["n_turns"] for row in traj_rows], 0.50),
        "turn_export_cap": per_cap,
        "tool_mix": dict(tool_mix),
        "reject_reasons": dict(reasons),
        "validation_failures": dict(failures),
        "contest_repos_excluded": sorted(CONTEST_REPOS),
        "system_prompt": SYSTEM_PATH.name,
        "thought_field": "thought -> reasoning_content; identical visible content dropped",
    }
    (OUT / "stats.json").write_bytes((json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    if traj_rows:
        (OUT / "sample_preview.json").write_bytes(
            (json.dumps(preview(chosen[0]), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        )
    print(json.dumps({k: stats[k] for k in ("trajectories", "turn_samples", "repos", "token_p50", "token_p95", "shards_read")}, ensure_ascii=False), flush=True)


CLEAN_MAX_TOKENS = 12288
KEEP_TOOLS = {"run_command", "read_file", "edit_file", "submit_patch"}


def turn_supervised(target: dict) -> bool:
    calls = target.get("tool_calls") or []
    if not calls:
        return False
    for call in calls:
        name = call["function"]["name"]
        args = call["function"]["arguments"]
        if name not in KEEP_TOOLS:
            return False
        if name == "edit_file" and is_test_path(str(args.get("filepath") or "")):
            return False
    return True


def turn_label(target: dict) -> str:
    names = [call["function"]["name"] for call in target["tool_calls"]]
    if "edit_file" in names:
        return "edit_file"
    return names[0]


def round_robin(rows: list[dict]) -> list[dict]:
    by_repo = defaultdict(list)
    for row in rows:
        by_repo[row["repo"]].append(row)
    rng = random.Random(SEED)
    for bucket in by_repo.values():
        rng.shuffle(bucket)
    repos = list(by_repo)
    rng.shuffle(repos)
    ordered = []
    pending = True
    while pending:
        pending = False
        for repo in repos:
            bucket = by_repo[repo]
            if not bucket:
                continue
            ordered.append(bucket.pop())
            pending = True
    return ordered


def fold_tool_content(text: str) -> str:
    if len(text) <= 600:
        return text
    return text[:300] + "\n...[truncated]...\n" + text[-300:]


def fold_history(messages: list[dict]) -> tuple[list[dict], int]:
    """Keep system, user, and the last two tool rounds intact. Fold older long tool text."""
    rounds: list[list[int]] = []
    current: list[int] | None = None
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant":
            current = []
            rounds.append(current)
        elif role == "tool" and current is not None:
            current.append(index)
    protected = set()
    for indexes in rounds[-2:]:
        protected.update(indexes)
    folded: list[dict] = []
    changed = 0
    for index, message in enumerate(messages):
        if message.get("role") != "tool" or index in protected:
            folded.append(message)
            continue
        content = message.get("content") or ""
        shrunk = fold_tool_content(content)
        if shrunk == content:
            folded.append(message)
            continue
        copied = dict(message)
        copied["content"] = shrunk
        folded.append(copied)
        changed += 1
    return folded, changed


def length_report(rows: list[dict]) -> dict:
    buckets = (3500, 4500, 5500, 6500, 8000, 10000, 12288)
    report = {}
    tools = sorted({row["tool"] for row in rows})
    for tool in tools:
        subset = [row["est_tokens"] for row in rows if row["tool"] == tool]
        report[tool] = {
            "n": len(subset),
            "p50": percentile(subset, 0.50),
            "p95": percentile(subset, 0.95),
            "min": min(subset) if subset else 0,
            "max": max(subset) if subset else 0,
            "le": {str(cap): sum(value <= cap for value in subset) for cap in buckets},
        }
    return report


def select_clean_turns(turns: list[dict]) -> list[dict]:
    edits = round_robin([row for row in turns if row["tool"] == "edit_file"])
    others = round_robin([row for row in turns if row["tool"] != "edit_file"])
    if len(edits) >= 1800:
        return edits[:1800]
    chosen = list(edits)
    for row in others:
        if len(chosen) >= 1600:
            break
        chosen.append(row)
    return chosen[:1800]


def cached_parquets() -> list[Path]:
    folder = CACHE / "data"
    found = []
    for path in sorted(folder.glob("tool-*.parquet")):
        if path.stat().st_size >= 8 and _parquet_magic(path):
            found.append(path)
    return found


def main_turns_clean(fold: bool = False) -> None:
    system = SYSTEM_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "\r" in system:
        raise SystemExit("system prompt contains CR")
    reasons = Counter()
    turns = []
    traj_ids = set()
    folded_tools = 0
    for path in cached_parquets():
        print(f"scan {path.name} {path.stat().st_size}", flush=True)
        for row in iter_rows(path):
            item, reason = convert_row(row, system, max_traj_tokens=None)
            reasons[reason] += 1
            if item is None:
                continue
            if item["instance_id"] in traj_ids:
                reasons["duplicate_instance"] += 1
                continue
            history = item["messages"]
            cursor = 2
            kept_here = 0
            for turn, target in enumerate(item["targets"]):
                if turn_supervised(target):
                    prompt = history[:cursor]
                    if fold:
                        prompt, n_fold = fold_history(prompt)
                        folded_tools += n_fold
                    tokens = est_tokens(prompt, [target])
                    if 0 < tokens <= CLEAN_MAX_TOKENS:
                        turns.append({
                            "instance_id": item["instance_id"],
                            "repo": item["repo"],
                            "turn": turn,
                            "n_turns": item["n_turns"],
                            "tool": turn_label(target),
                            "est_tokens": tokens,
                            "est_method": "chars/4",
                            "messages": prompt,
                            "target": target,
                            "tools": TOOL_SCHEMAS,
                        })
                        kept_here += 1
                    else:
                        reasons["turn_token_cap"] += 1
                else:
                    reasons["dropped_supervision"] += 1
                cursor += 1 + len(target["tool_calls"])
            if kept_here:
                traj_ids.add(item["instance_id"])
            else:
                reasons["traj_no_clean_turn"] += 1
        print(f"qualifying_turns {len(turns)}", flush=True)
    chosen = turns if fold else select_clean_turns(turns)
    testbed = 0
    test_edits = 0
    write_files = 0
    for row in chosen:
        blob = json.dumps(row, ensure_ascii=False)
        testbed += blob.count("/testbed")
        if row["tool"] == "write_file":
            write_files += 1
        for call in row["target"]["tool_calls"]:
            if call["function"]["name"] == "edit_file" and is_test_path(call["function"]["arguments"].get("filepath", "")):
                test_edits += 1
    empty_user = 0
    for row in chosen:
        user = row["messages"][1].get("content") if len(row["messages"]) > 1 else ""
        if not str(user).strip():
            empty_user += 1
    if testbed or test_edits or write_files or empty_user:
        raise SystemExit(
            f"audit failed testbed={testbed} test_edits={test_edits} write_file={write_files} empty_user={empty_user}"
        )
    out_name = "turns_clean_v2.jsonl" if fold else "turns_clean.jsonl"
    stats_name = "stats_clean_v2.json" if fold else "stats_clean.json"
    write_jsonl(OUT / out_name, chosen)
    tokens = [row["est_tokens"] for row in chosen]
    le_6500 = [row for row in chosen if row["est_tokens"] <= 6500]
    stats = {
        "file": out_name,
        "history_fold": fold,
        "folded_tool_messages": folded_tools,
        "source_pr_description_required": True,
        "trajectories": len({row["instance_id"] for row in chosen}),
        "turn_samples": len(chosen),
        "repos": len({row["repo"] for row in chosen}),
        "tool_mix": dict(Counter(row["tool"] for row in chosen)),
        "est_method": "chars/4",
        "token_cap": CLEAN_MAX_TOKENS,
        "token_p50": percentile(tokens, 0.50),
        "token_p95": percentile(tokens, 0.95),
        "token_min": min(tokens) if tokens else 0,
        "token_max": max(tokens) if tokens else 0,
        "testbed_hits": testbed,
        "test_edits": test_edits,
        "write_file_turns": write_files,
        "qualifying_before_cap": len(turns),
        "reject_reasons": dict(reasons),
        "le_6500": {
            "n": len(le_6500),
            "tool_mix": dict(Counter(row["tool"] for row in le_6500)),
        },
        "by_tool": length_report(chosen),
    }
    if fold and (OUT / "turns_clean.jsonl").is_file():
        previous = [json.loads(line) for line in (OUT / "turns_clean.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        previous_le = [row for row in previous if row["est_tokens"] <= 6500]
        stats["v1_le_6500"] = {
            "n": len(previous_le),
            "tool_mix": dict(Counter(row["tool"] for row in previous_le)),
        }
    (OUT / stats_name).write_bytes((json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({
        "file": out_name,
        "turn_samples": stats["turn_samples"],
        "tool_mix": stats["tool_mix"],
        "le_6500": stats["le_6500"],
        "v1_le_6500": stats.get("v1_le_6500"),
        "folded_tool_messages": folded_tools,
        "testbed_hits": testbed,
        "test_edits": test_edits,
        "write_file_turns": write_files,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clean public SWE-smith trajectories onto the harness tool schema.")
    parser.add_argument("--turns-v2", action="store_true", help="History-fold pass. Writes turns_clean_v2.jsonl.")
    parser.add_argument("--turns-clean", action="store_true", help="Second-pass clean. Writes turns_clean.jsonl.")
    parser.add_argument("--system-prompt", default=os.environ.get("GEMMA4_SYSTEM_PROMPT", ""))
    parser.add_argument("--out", default=os.environ.get("GEMMA4_CLEAN_OUT", ""))
    parser.add_argument("--cache", default=os.environ.get("GEMMA4_CLEAN_CACHE", ""))
    args = parser.parse_args()
    _apply_paths(args.system_prompt, args.out, args.cache)
    if args.turns_v2:
        main_turns_clean(fold=True)
    elif args.turns_clean:
        main_turns_clean()
    else:
        main()

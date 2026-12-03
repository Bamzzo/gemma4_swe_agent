"""Compile declarative bundles with adk_submission.

The package ships in the competition wheelhouse. This checker does not install it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _limits():
    from adk_submission import GenerationConstraints, NumericRange, SubmissionLimits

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
    return limits, generation


def compile_dir(path: Path) -> str:
    from adk_submission import ModelRegistry, compile_submission

    limits, generation = _limits()
    names = (
        "run_command", "read_file", "edit_file", "write_file", "get_status",
        "submit_patch", "get_code_neighbors", "search_similar_code", "get_code_subgraph",
    )

    def tool(name: str):
        def _fn(*_args, **_kwargs):
            return None

        _fn.__name__ = name
        return _fn

    models = ModelRegistry()
    models.register("gemma-4-31b-it-qat-w4a16-ct", "gemma-4-31b-it-qat-w4a16-ct")
    agent = compile_submission(
        submission_dir=path,
        tool_registry={name: tool(name) for name in names},
        model_registry=models,
        limits=limits,
        generation_constraints=generation,
    )
    return f"{type(agent).__name__} name={agent.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile agent directories.")
    parser.add_argument("dirs", nargs="*", type=Path)
    args = parser.parse_args()
    try:
        import adk_submission  # noqa: F401
    except ImportError:
        print(
            "adk_submission is not installed. Use the competition wheelhouse "
            "or an environment that already provides it. Nothing was compiled.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    root = Path(__file__).resolve().parents[1] / "agents"
    targets = args.dirs or [
        root / "v07_short",
        root / "v14_analyzer",
        root / "v15_toolcap",
        root / "v19_lineage",
    ]
    failed = 0
    for path in targets:
        try:
            print(path.name, compile_dir(path))
            print(path.name, "COMPILE_RC 0")
        except Exception as exc:
            failed += 1
            print(path.name, "COMPILE_RC 1", type(exc).__name__, exc)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

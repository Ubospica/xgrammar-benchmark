#!/usr/bin/env python3
"""Paired llguidance/xgrammar benchmark for six JSON and structural-tag cases."""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import math
import os
import platform
import random
import select
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import llguidance
import llguidance.hf
import llguidance.numpy as llg_numpy
import numpy as np
import torch
import xgrammar as xgr
from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
RESOURCES = HERE / "resources"
DEFAULT_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
END = "}\n</tool_call>"
PURE_TEXT = (
    "I can answer this directly without calling a tool. The request is informational, "
    "so a short explanation is more useful than an external action."
)
CASES = (
    "jsonschemabench",
    "xgrammar_benchmark",
    "large_json_schema",
    "large_structural_tag_200",
    "small_json_schema",
    "small_structural_tag",
)


def load_tokenizer(source: str):
    path = Path(source)
    return AutoTokenizer.from_pretrained(
        path if path.exists() else source,
        local_files_only=path.exists(),
    )


@dataclass
class Task:
    case: str
    task_id: str
    kind: str
    spec: object
    valid: list[list[int]]
    invalid: list[list[int]]
    size: int
    mode: str = "cold"
    scale: int = 0


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[max(0, math.ceil(q * len(values)) - 1)]


def stats(values: list[float]) -> dict[str, float]:
    return {
        "avg": statistics.mean(values),
        "p50": statistics.median(values),
        "p90": percentile(values, 0.90),
    }


def bit_set(mask, token_id: int) -> bool:
    return bool((int(mask[0, token_id // 32]) >> (token_id % 32)) & 1)


def make_tag(name: str, schema: dict) -> tuple[str, dict, str]:
    return f'<tool_call>\n{{"name": "{name}", "arguments": ', schema, END


def tool_call(tag: dict) -> str:
    begin, _, end = make_tag(tag["name"], tag["schema"])
    value = json.dumps(tag["value"], ensure_ascii=False, separators=(",", ":"))
    return begin + value + end


def tag_trajectories(data: dict) -> list[str]:
    tags = data["tags"]
    texts = [PURE_TEXT]
    for index in data.get("trajectory_indices", range(len(tags))):
        tag = tags[index]
        texts.append(f'I will call "{tag["name"]}" now.\n' + tool_call(tag))
    for a, b in data.get("parallel_indices", []):
        texts.append("I will make two tool calls.\n" + tool_call(tags[a]) + "\n" + tool_call(tags[b]))
    return texts


def llg_tag_grammar(tags: list[dict]) -> str:
    values = []
    for tag in tags:
        begin, schema, end = make_tag(tag["name"], tag["schema"])
        values.append(
            llguidance.StructTag(
                trigger="<tool_call>", begin=begin, grammar=schema, end=end
            )
        )
    grammar = llguidance.StructTag.to_grammar(values, assume_special=True)
    # Keep both Qwen tool-call markers special while allowing the schema's final
    # brace and the forced outer brace to sit on opposite grammar boundaries.
    return grammar.replace('"}\\n</tool_call>"', '"}\\n" </tool_call>')


class XGrammarEngine:
    name = "xgrammar"

    def __init__(self, tokenizer, tokenizer_info):
        self.tokenizer_info = tokenizer_info
        self.warm_compiler = xgr.GrammarCompiler(
            tokenizer_info, max_threads=1, cache_enabled=True
        )
        self.compiler = self.warm_compiler
        self.mask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)

    def prepare(self, task: Task) -> None:
        self.compiler = (
            xgr.GrammarCompiler(
                self.tokenizer_info, max_threads=1, cache_enabled=False
            )
            if task.mode == "cold"
            else self.warm_compiler
        )

    def compile(self, task: Task):
        if task.kind == "json":
            compiled = self.compiler.compile_json_schema(
                task.spec,
                any_whitespace=True,
                strict_mode=False,
            )
        else:
            tags = []
            for tag in task.spec:
                begin, schema, end = make_tag(tag["name"], tag["schema"])
                tags.append(
                    xgr.StructuralTagItem(
                        begin=begin, schema=json.dumps(schema), end=end
                    )
                )
            grammar = xgr.Grammar.from_structural_tag(tags, ["<tool_call>"])
            compiled = self.compiler.compile_grammar(grammar)
        return xgr.GrammarMatcher(compiled)

    def reset(self, matcher) -> None:
        matcher.reset()

    def clone(self, matcher):
        return matcher.fork()

    def fill(self, matcher) -> None:
        matcher.fill_next_token_bitmask(self.mask)

    def allowed(self, token_id: int) -> bool:
        return bit_set(self.mask, token_id)

    def consume(self, matcher, token_id: int) -> bool:
        return matcher.accept_token(token_id)

    def completed(self, matcher) -> bool:
        return matcher.is_completed()


class LLGuidanceEngine:
    name = "llguidance"

    def __init__(self, tokenizer, llg_tokenizer):
        self.tokenizer = llg_tokenizer
        self.mask = llg_numpy.allocate_token_bitmask(1, llg_tokenizer.vocab_size)

    def prepare(self, task: Task) -> None:
        pass

    def compile(self, task: Task):
        if task.kind == "json":
            grammar = llguidance.LLMatcher.grammar_from_json_schema(task.spec)
        else:
            grammar = llg_tag_grammar(task.spec)
        matcher = llguidance.LLMatcher(self.tokenizer, grammar, log_level=0)
        if matcher.is_error():
            raise ValueError(matcher.get_error())
        return matcher

    def reset(self, matcher) -> None:
        if not matcher.reset():
            raise ValueError(matcher.get_error())

    def clone(self, matcher):
        return matcher.deep_copy()

    def fill(self, matcher) -> None:
        llg_numpy.fill_next_token_bitmask(matcher, self.mask, 0)

    def allowed(self, token_id: int) -> bool:
        return bit_set(self.mask, token_id)

    def consume(self, matcher, token_id: int) -> bool:
        return matcher.consume_token(token_id)

    def completed(self, matcher) -> bool:
        return matcher.is_accepting()


def accepts(engine, matcher, tokens: list[int], require_complete: bool) -> bool:
    engine.reset(matcher)
    matcher = engine.clone(matcher)
    for token_id in tokens:
        if not engine.consume(matcher, token_id):
            return False
    return engine.completed(matcher) if require_complete else True


def run_engine(engine, task: Task) -> tuple[dict | None, str | None]:
    matcher = None
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        engine.prepare(task)
        started = time.perf_counter_ns()
        matcher = engine.compile(task)
        compile_ns = time.perf_counter_ns() - started

        mask_ns = 0
        mask_count = 0
        for tokens in task.valid:
            engine.reset(matcher)
            for token_id in tokens:
                started = time.perf_counter_ns()
                engine.fill(matcher)
                mask_ns += time.perf_counter_ns() - started
                mask_count += 1
                if not engine.allowed(token_id) or not engine.consume(matcher, token_id):
                    return None, f"rejected valid token {mask_count}"
            if task.kind == "json" and not engine.completed(matcher):
                return None, "valid trajectory is not complete"

        for tokens in task.invalid:
            if accepts(engine, matcher, tokens, require_complete=True):
                return None, "accepted invalid trajectory"

        compile_ms = compile_ns / 1e6
        mask_ms = mask_ns / 1e6
        return {
            "case": task.case,
            "task_id": task.task_id,
            "engine": engine.name,
            "compile_ms": compile_ms,
            "mask_ms": mask_ms,
            "e2e_ms": compile_ms + mask_ms,
            "mask_calls": mask_count,
            "mask_us_per_token": mask_ns / mask_count / 1e3,
            "input_size": task.size,
            "mode": task.mode,
            "scale": task.scale,
        }, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:500]}"
    finally:
        if gc_enabled:
            gc.enable()


def encode_json(tokenizer, value) -> list[int]:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return tokenizer.encode(text, add_special_tokens=False)


def json_task(tokenizer, case: str, task_id: str, data: dict) -> Task:
    return Task(
        case=case,
        task_id=task_id,
        kind="json",
        spec=data["schema"],
        valid=[encode_json(tokenizer, value) for value in data["valid"]],
        invalid=[encode_json(tokenizer, value) for value in data.get("invalid", [])],
        size=len(json.dumps(data["schema"], ensure_ascii=False)),
    )


def tag_task(tokenizer, case: str, task_id: str, data: dict) -> Task:
    texts = tag_trajectories(data)
    return Task(
        case=case,
        task_id=task_id,
        kind="tag",
        spec=data["tags"],
        valid=[tokenizer.encode(text, add_special_tokens=False) for text in texts],
        invalid=[],
        size=len(data["tags"]),
    )


def corpus_tasks(tokenizer, case: str, args) -> Iterable[Task]:
    filename = (
        f"jsonschemabench_{args.jsonschemabench_resource}"
        if case == "jsonschemabench"
        else case
    )
    path = RESOURCES / f"{filename}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if case == "jsonschemabench":
        for index, row in enumerate(rows):
            if args.jsonschemabench_limit and index >= args.jsonschemabench_limit:
                return
            yield json_task(tokenizer, case, row["id"], row)
    else:
        emitted = 0
        scales = [int(value) for value in args.xgrammar_scales.split(",")]
        for scale in scales:
            sampled = []
            for repetition in range(args.xgrammar_reps):
                rng = random.Random(f"{args.seed}:{scale}:{repetition}")
                tags = rng.sample(rows, scale)
                indices = list(range(scale))
                if scale > args.max_tool_trajectories:
                    indices = rng.sample(indices, args.max_tool_trajectories)
                pairs = [rng.sample(range(scale), 2) if scale > 1 else [0, 0] for _ in range(4)]
                sampled.append({
                    "tags": tags,
                    "trajectory_indices": indices,
                    "parallel_indices": pairs,
                })
            for mode in ("cold", "warm"):
                for repetition, data in enumerate(sampled):
                    if args.xgrammar_benchmark_limit and emitted >= args.xgrammar_benchmark_limit:
                        return
                    task = tag_task(
                        tokenizer,
                        case,
                        f"scale={scale}:mode={mode}:rep={repetition}",
                        data,
                    )
                    task.mode = mode
                    task.scale = scale
                    yield task
                    emitted += 1


def fixed_tasks(tokenizer, case: str, repetitions: int) -> Iterable[Task]:
    data = json.loads((RESOURCES / f"{case}.json").read_text())
    for repetition in range(repetitions):
        if case.endswith("json_schema"):
            yield json_task(tokenizer, case, str(repetition), data)
        else:
            yield tag_task(tokenizer, case, str(repetition), data)


def tasks_for_case(tokenizer, case: str, args) -> Iterable[Task]:
    if case in ("jsonschemabench", "xgrammar_benchmark"):
        return corpus_tasks(tokenizer, case, args)
    return fixed_tasks(tokenizer, case, args.fixed_repetitions)


class EngineWorker:
    """Restartable engine worker; task timing happens entirely in the child."""

    def __init__(self, name: str, args, log):
        self.name = name
        self.args = args
        self.log = log
        self.process = None
        self.start()

    def start(self) -> None:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            self.name,
            "--tokenizer",
            self.args.tokenizer,
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        message = self._read_json(120)
        if not message.get("ready"):
            raise RuntimeError(f"{self.name} worker failed to start: {message}")

    def _read_json(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError(f"{self.name} worker timed out")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} worker exited ({self.process.poll()})")
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                self.log.write(f"unexpected worker stdout: {line}")
                self.log.flush()

    def run(self, task: Task) -> tuple[dict | None, str | None]:
        timed_out = False
        timeout = 25.0 if task.case == "large_json_schema" else self.args.task_timeout

        def terminate_on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            if self.process is not None:
                try:
                    os.kill(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        watchdog = threading.Timer(timeout, terminate_on_timeout)
        try:
            self.process.stdin.write(json.dumps(task.__dict__, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            watchdog.start()
            message = self._read_json(timeout + 10)
            return message["result"], message["error"]
        except Exception as exc:
            error = (
                f"TimeoutError: {self.name} exceeded {timeout}s"
                if timed_out
                else f"{type(exc).__name__}: {exc}"
            )
            watchdog.cancel()
            self.stop()
            self.start()
            return None, error
        finally:
            watchdog.cancel()

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def worker_main(args) -> None:
    tokenizer = load_tokenizer(args.tokenizer)
    if args.worker == "xgrammar":
        tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=len(tokenizer))
        engine = XGrammarEngine(tokenizer, tokenizer_info)
    else:
        llg_tokenizer = llguidance.hf.from_tokenizer(tokenizer, n_vocab=len(tokenizer))
        engine = LLGuidanceEngine(tokenizer, llg_tokenizer)
    for case in ("small_json_schema", "small_structural_tag"):
        warmup = next(iter(fixed_tasks(tokenizer, case, 1)))
        _, error = run_engine(engine, warmup)
        if error:
            raise RuntimeError(f"{case} warmup failed: {error}")
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        task = Task(**json.loads(line))
        result, error = run_engine(engine, task)
        print(json.dumps({"result": result, "error": error}), flush=True)


def summarize(results: list[dict], attempts: dict, output: Path, metadata: dict) -> None:
    rows = []
    for case in CASES:
        for engine in ("llguidance", "xgrammar"):
            selected = [r for r in results if r["case"] == case and r["engine"] == engine]
            if not selected:
                continue
            row = {
                "case": case,
                "engine": engine,
                "attempted": attempts[case],
                "passed_both": len(selected),
                "excluded": attempts[case] - len(selected),
                "avg_mask_calls": statistics.mean(r["mask_calls"] for r in selected),
            }
            for metric in ("compile_ms", "mask_ms", "e2e_ms", "mask_us_per_token"):
                values = [r[metric] for r in selected]
                for stat, value in stats(values).items():
                    row[f"{metric}_{stat}"] = value
            rows.append(row)

    fields = list(rows[0])
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    breakdown = []
    for scale in sorted({r["scale"] for r in results if r["case"] == "xgrammar_benchmark"}):
        for mode in ("cold", "warm"):
            for engine in ("llguidance", "xgrammar"):
                selected = [
                    r
                    for r in results
                    if r["case"] == "xgrammar_benchmark"
                    and r["scale"] == scale
                    and r["mode"] == mode
                    and r["engine"] == engine
                ]
                if not selected:
                    continue
                row = {"scale": scale, "mode": mode, "engine": engine, "n": len(selected)}
                for metric in ("compile_ms", "mask_ms", "e2e_ms", "mask_us_per_token"):
                    for stat, value in stats([r[metric] for r in selected]).items():
                        row[f"{metric}_{stat}"] = value
                breakdown.append(row)
    if breakdown:
        fields = list(breakdown[0])
        with (output / "xgrammar_breakdown.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(breakdown)
        (output / "xgrammar_breakdown.json").write_text(json.dumps(breakdown, indent=2) + "\n")
    metadata["attempts"] = attempts
    metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    lines = [
        "# Generated benchmark results",
        "",
        "Only paired tasks that passed both engines are included. Times are milliseconds per task; mask time is the sum of all valid-trajectory mask fills.",
        "",
        "| case | engine | pass/attempt | compile avg/p50/p90 | mask avg/p50/p90 | e2e avg/p50/p90 | mask us/token avg/p50/p90 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        group = lambda metric: "/".join(
            f"{row[f'{metric}_{stat}']:.3f}" for stat in ("avg", "p50", "p90")
        )
        lines.append(
            f"| {row['case']} | {row['engine']} | {row['passed_both']}/{row['attempted']} "
            f"| {group('compile_ms')} | {group('mask_ms')} | {group('e2e_ms')} "
            f"| {group('mask_us_per_token')} |"
        )
    if breakdown:
        lines.extend(
            [
                "",
                "## xgrammar_benchmark breakdown",
                "",
                "| tools | mode | engine | n | compile avg/p50/p90 | mask avg/p50/p90 | e2e avg/p50/p90 | mask us/token avg/p50/p90 |",
                "|---:|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in breakdown:
            group = lambda metric: "/".join(
                f"{row[f'{metric}_{stat}']:.3f}" for stat in ("avg", "p50", "p90")
            )
            lines.append(
                f"| {row['scale']} | {row['mode']} | {row['engine']} | {row['n']} "
                f"| {group('compile_ms')} | {group('mask_ms')} | {group('e2e_ms')} "
                f"| {group('mask_us_per_token')} |"
            )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("llguidance", "xgrammar"), help=argparse.SUPPRESS)
    parser.add_argument("--cases", default=",".join(CASES), help="comma-separated case names")
    parser.add_argument("--fixed-repetitions", type=int, default=1)
    parser.add_argument(
        "--jsonschemabench-resource",
        choices=("quick", "sample"),
        default="quick",
        help="100-task quick sample or 977-task extended sample",
    )
    parser.add_argument("--jsonschemabench-limit", type=int, default=10, help="0 means all tasks")
    parser.add_argument("--xgrammar-benchmark-limit", type=int, default=0, help="0 means all tasks")
    parser.add_argument("--xgrammar-scales", default="1,2,5,10,20,50,100,200,400")
    parser.add_argument("--xgrammar-reps", type=int, default=1)
    parser.add_argument("--max-tool-trajectories", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-timeout", type=float, default=10, help="seconds per engine/task")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker:
        worker_main(args)
        return
    cases = args.cases.split(",")
    unknown = set(cases) - set(CASES)
    if unknown:
        raise SystemExit(f"unknown cases: {sorted(unknown)}")
    output = Path(args.output) if args.output else HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)

    tokenizer = load_tokenizer(args.tokenizer)
    worker_log = (output / "workers.log").open("a", buffering=1)
    workers = {
        name: EngineWorker(name, args, worker_log)
        for name in ("llguidance", "xgrammar")
    }

    metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "versions": {
            "llguidance": version("llguidance"),
            "xgrammar": version("xgrammar"),
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "numpy": np.__version__,
        },
        "tokenizer": args.tokenizer,
        "vocab_size": len(tokenizer),
        "settings": {
            "xgrammar_max_threads": 1,
            "xgrammar_cache_enabled": False,
            "xgrammar_any_whitespace": True,
            "xgrammar_strict_mode": False,
            "fixed_repetitions": args.fixed_repetitions,
            "xgrammar_scales": args.xgrammar_scales,
            "xgrammar_reps": args.xgrammar_reps,
            "task_timeout_seconds": args.task_timeout,
        },
    }
    results = []
    attempts = {case: 0 for case in CASES}
    raw = (output / "raw.jsonl").open("w")
    qualification = (output / "qualification.jsonl").open("w")
    overall = 0
    started = time.monotonic()
    for case in cases:
        passed = 0
        for task in tasks_for_case(tokenizer, case, args):
            attempts[case] += 1
            overall += 1
            pair = {}
            errors = {}
            pair["llguidance"], errors["llguidance"] = workers["llguidance"].run(task)
            if pair["llguidance"]:
                pair["xgrammar"], errors["xgrammar"] = workers["xgrammar"].run(task)
            else:
                pair["xgrammar"], errors["xgrammar"] = None, "skipped after llguidance failure"
            ok = all(pair.values())
            qualification.write(
                json.dumps(
                    {"case": case, "task_id": task.task_id, "passed_both": ok, "errors": errors},
                    ensure_ascii=False,
                )
                + "\n"
            )
            if ok:
                passed += 1
                for engine_name in ("llguidance", "xgrammar"):
                    record = pair[engine_name]
                    results.append(record)
                    raw.write(json.dumps(record) + "\n")
            if attempts[case] % 100 == 0:
                raw.flush()
                qualification.flush()
                elapsed = time.monotonic() - started
                print(
                    f"{case}: {attempts[case]} attempted, {passed} paired passes, {elapsed:.1f}s elapsed",
                    flush=True,
                )
        print(f"{case}: complete, {passed}/{attempts[case]} passed both", flush=True)
    raw.close()
    qualification.close()
    for worker in workers.values():
        worker.stop()
    worker_log.close()
    metadata["elapsed_seconds"] = time.monotonic() - started
    summarize(results, attempts, output, metadata)
    print(f"results: {output}", flush=True)


if __name__ == "__main__":
    main()

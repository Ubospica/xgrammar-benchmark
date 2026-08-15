#!/usr/bin/env python3
"""Standalone XGrammar/llguidance latency benchmark (local or Modal)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPT = (
    Path("/benchmark/benchmark.py")
    if Path("/benchmark/benchmark.py").is_file()
    else Path(__file__).resolve()
)
ROOT = Path("/benchmark") if Path("/benchmark/resources").is_dir() else SCRIPT.parent
RESOURCES = ROOT / "resources"
RESULTS = ROOT / "results"
END = "}\n</tool_call>"
ENGINE_NAMES = ("xgrammar", "llguidance")
TOKENIZER_NAMES = ("gpt-oss", "kimi-k3", "deepseek-v4-pro")
WORKLOAD_NAMES = (
    "structural-large",
    "structural-small",
    "jsonschema-large",
    "jsonschema-small",
    "tool-dataset",
    "schema-dataset",
)

TOKENIZERS = {name: RESOURCES / "models" / name for name in TOKENIZER_NAMES}

WORKLOADS = {
    "structural-large": {
        "kind": "structural-large",
        "data": RESOURCES / "selected" / "functions-all.jsonl",
    },
    "structural-small": {
        "kind": "structural-small",
        "data": RESOURCES / "selected" / "functions-small.jsonl",
    },
    "jsonschema-large": {
        "kind": "json-files",
        "data": RESOURCES / "selected" / "json-large",
    },
    "jsonschema-small": {
        "kind": "json-files",
        "data": RESOURCES / "selected" / "json-small",
    },
    "tool-dataset": {
        "kind": "structural-dataset",
        "data": RESOURCES / "selected" / "functions-all.jsonl",
    },
    "schema-dataset": {
        "kind": "schema-dataset",
        "data": RESOURCES / "schema-1020.json",
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower, upper = math.floor(index), math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    samples = list(values)
    return {
        "count": len(samples),
        "mean": statistics.fmean(samples) if samples else None,
        "p50": percentile(samples, 0.50),
        "p90": percentile(samples, 0.90),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(
        candidate for candidate in path.rglob("*") if candidate.is_file()
    ):
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(item)))
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def package_identity(name: str) -> dict[str, Any]:
    result: dict[str, Any] = {"version": package_version(name)}
    try:
        module = __import__(name)
        module_path = Path(module.__file__).resolve()
        result.update(
            {"module": str(module_path), "module_sha256": sha256_file(module_path)}
        )
        result["native_files"] = [
            {
                "name": path.name,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(module_path.parent.glob("*.so"))
        ]
    except (ImportError, OSError, TypeError):
        pass
    return result


def read_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def synth(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return "example"
    if schema.get("enum"):
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    schema_type = schema.get("type", "string")
    if isinstance(schema_type, list):
        schema_type = next(
            (item for item in schema_type if item != "null"), schema_type[0]
        )
    if schema_type == "string":
        return "example"
    if schema_type == "integer":
        return int(schema.get("minimum", 1))
    if schema_type == "number":
        return float(schema.get("minimum", 1.5))
    if schema_type == "boolean":
        return True
    if schema_type == "null":
        return None
    if schema_type == "array":
        count = max(1, int(schema.get("minItems", 1)))
        return [synth(schema.get("items", {})) for _ in range(count)]
    if schema_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", list(properties))
        return {key: synth(properties[key]) for key in required if key in properties}
    return "example"


def structural_spec(function: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    schema = (
        function.get("json_schema")
        or function.get("parameters")
        or {
            "type": "object",
            "properties": {},
        }
    )
    if schema.get("type") == "dict":
        schema = {**schema, "type": "object"}
    begin = f'<tool_call>\n{{"name": {json.dumps(function["name"])}, "arguments": '
    return begin, schema, END


def structural_text(function: dict[str, Any]) -> str:
    begin, schema, end = structural_spec(function)
    return (
        "I will call the requested tool.\n" + begin + compact_json(synth(schema)) + end
    )


class Engine:
    def __init__(
        self, name: str, tokenizer_name: str, model: Path, config: dict[str, Any]
    ):
        from transformers import AutoTokenizer

        self.name = name
        self.tokenizer_name = tokenizer_name
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, local_files_only=True, trust_remote_code=True
        )
        if name == "xgrammar":
            import xgrammar as xgr

            self.xgr = xgr
            self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(
                self.tokenizer, vocab_size=len(self.tokenizer)
            )
            self.bitmask = xgr.allocate_token_bitmask(1, self.tokenizer_info.vocab_size)
            self.reset_compiler()
        else:
            import llguidance
            from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

            self.llguidance = llguidance
            self.fill_llg_mask = fill_next_token_bitmask
            if tokenizer_name == "kimi-k3":
                # Kimi-K3's official tokenizer is a custom slow HF wrapper around
                # tiktoken. llguidance's HF adapter accepts only fast tokenizers,
                # so pass the exact underlying official Encoding instead.
                import llguidance.tiktoken

                self.llg_tokenizer = llguidance.tiktoken.lltokenizer_from_encoding(
                    self.tokenizer.model,
                    n_vocab=len(self.tokenizer),
                    eos_token=self.tokenizer.eos_token_id,
                )
            else:
                import llguidance.hf

                self.llg_tokenizer = llguidance.hf.from_tokenizer(self.tokenizer)
            self.bitmask = allocate_token_bitmask(1, self.llg_tokenizer.vocab_size)

    def reset_compiler(self) -> None:
        if self.name != "xgrammar":
            return
        self.compiler = self.xgr.GrammarCompiler(
            self.tokenizer_info,
            max_threads=self.config["threads"],
            cache_enabled=self.config["cache"] == "enabled",
            enable_dynamic_compilation=self.config["compilation_mode"] == "dynamic",
        )

    def compile_schema(self, schema: dict[str, Any]) -> Any:
        if self.name == "xgrammar":
            return self.compiler.compile_json_schema(
                compact_json(schema),
                any_whitespace=False,
                strict_mode=True,
                any_order=False,
            )
        grammar = compact_json({"grammars": [{"json_schema": schema}]})
        matcher = self.llguidance.LLMatcher(self.llg_tokenizer, grammar)
        if matcher.is_error():
            raise ValueError(matcher.get_error())
        return matcher

    def compile_structural(self, specs: list[tuple[str, dict[str, Any], str]]) -> Any:
        if self.name == "xgrammar":
            tags = [
                self.xgr.StructuralTagItem(
                    begin=begin, schema=compact_json(schema), end=end
                )
                for begin, schema, end in specs
            ]
            return self.compiler.compile_structural_tag(tags, ["<tool_call>"])
        tags = [
            self.llguidance.StructTag(
                trigger="<tool_call>", begin=begin, grammar=schema, end=end
            )
            for begin, schema, end in specs
        ]
        # The frozen benchmark trigger is literal text, not a registered special
        # token in any of the three target tokenizers.
        grammar = self.llguidance.StructTag.to_grammar(tags, assume_special=False)
        matcher = self.llguidance.LLMatcher(self.llg_tokenizer, grammar)
        if matcher.is_error():
            raise ValueError(matcher.get_error())
        return matcher

    def traverse(self, compiled: Any, text: str) -> tuple[list[float], int, int]:
        matcher = (
            self.xgr.GrammarMatcher(compiled)
            if self.name == "xgrammar"
            else compiled.deep_copy()
        )
        # Kimi-K3's official remote tokenizer provides a raw-text encode path;
        # Hugging Face kwargs select its substantially slower compatibility path.
        # Neither branch adds BOS/EOS tokens.
        token_ids = (
            self.tokenizer.encode(text)
            if self.tokenizer_name == "kimi-k3"
            else self.tokenizer.encode(text, add_special_tokens=False)
        )
        mask_us: list[float] = []
        accepted = 0
        for token_id in token_ids:
            started = time.perf_counter_ns()
            if self.name == "xgrammar":
                need_apply = matcher.fill_next_token_bitmask(self.bitmask)
            else:
                self.fill_llg_mask(matcher, self.bitmask, 0)
                need_apply = True
            mask_us.append((time.perf_counter_ns() - started) / 1000.0)
            allowed = True
            if need_apply:
                word = int(self.bitmask[0, token_id // 32])
                allowed = bool(word & (1 << (token_id % 32)))
            if not allowed:
                break
            if self.name == "xgrammar":
                if not matcher.accept_token(token_id):
                    break
            else:
                matcher.consume_token(token_id)
                if matcher.is_error():
                    break
            accepted += 1
        return mask_us, accepted, len(token_ids)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def valid_test_text(data: dict[str, Any]) -> str:
    valid = next((test for test in data.get("tests", []) if test.get("valid")), None)
    value = valid["data"] if valid is not None else synth(data["schema"])
    return json.dumps(value, ensure_ascii=False)


def load_cases(workload: str, config: dict[str, Any]) -> tuple[Any | None, list[Any]]:
    spec = WORKLOADS[workload]
    kind, path = spec["kind"], spec["data"]
    limit = config["max_items"]
    if kind == "json-files":
        measured = sorted(path.glob("*.json"))
        context = None
    elif kind == "structural-small":
        measured = load_jsonl(path)
        context = None
    elif kind == "structural-dataset":
        measured = load_jsonl(path)
        context = None
    elif kind == "schema-dataset":
        measured = json.loads(path.read_text(encoding="utf-8"))["schema_cases"]
        context = None
    elif kind == "structural-large":
        pool = load_jsonl(path)
        functions = random.Random(config["seed"]).sample(
            pool, config["large_functions"]
        )
        return functions, list(range(config["large_trials"]))
    else:
        raise ValueError(kind)
    if limit:
        measured = measured[:limit]
    return context, measured


def measure_case(
    engine: Engine,
    workload: str,
    case: Any,
    large_functions: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[float]]:
    kind = WORKLOADS[workload]["kind"]
    if kind == "json-files":
        data = json.loads(case.read_text(encoding="utf-8"))
        case_id, schema, text = case.name, data["schema"], valid_test_text(data)
        compile_fn = lambda: engine.compile_schema(schema)
        texts = [text]
    elif kind in ("structural-small", "structural-dataset"):
        case_id = case["name"]
        compile_fn = lambda: engine.compile_structural([structural_spec(case)])
        texts = [structural_text(case)]
    elif kind == "schema-dataset":
        case_id, schema = case["id"], case["schema"]
        text = json.dumps(case["value"], ensure_ascii=False)
        compile_fn = lambda: engine.compile_schema(schema)
        texts = [text]
    else:
        assert large_functions is not None
        case_id = f"trial-{case}"
        specs = [structural_spec(function) for function in large_functions]
        texts = ["This answer does not require a tool call."]
        texts += [structural_text(function) for function in large_functions[:15]]
        engine.reset_compiler()
        compile_fn = lambda: engine.compile_structural(specs)

    try:
        started = time.perf_counter_ns()
        compiled = compile_fn()
        compile_ms = (time.perf_counter_ns() - started) / 1e6
        masks: list[float] = []
        accepted_tokens = total_tokens = 0
        for text in texts:
            timings, accepted, total = engine.traverse(compiled, text)
            masks.extend(timings)
            accepted_tokens += accepted
            total_tokens += total
        mask_total_ms = sum(masks) / 1000.0
        status = "ok" if accepted_tokens == total_tokens else "rejected"
        return (
            {
                "id": case_id,
                "status": status,
                "compile_ms": compile_ms,
                "mask_calls": len(masks),
                "mask_total_ms": mask_total_ms,
                "e2e_ms": compile_ms + mask_total_ms,
                "accepted_tokens": accepted_tokens,
                "total_tokens": total_tokens,
                "maskgen_us": masks,
            },
            masks,
        )
    except (
        Exception
    ) as error:  # Keep the full workload running and expose every exclusion.
        return {"id": case_id, "status": "error", "error": repr(error)[:1000]}, []


def run_workload(
    engine_name: str,
    tokenizer_name: str,
    workload: str,
    round_index: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    spec = WORKLOADS[workload]
    engine = Engine(engine_name, tokenizer_name, TOKENIZERS[tokenizer_name], config)
    context, cases = load_cases(workload, config)
    large_functions = context if spec["kind"] == "structural-large" else None

    records: list[dict[str, Any]] = []
    for case_index, case in enumerate(cases):
        record, _ = measure_case(engine, workload, case, large_functions)
        # IDs in the frozen function corpus are not unique. Include the stable
        # ordinal so paired summaries preserve every input occurrence.
        record["sample_id"] = f"r{round_index}:i{case_index}:{record['id']}"
        records.append(record)
    return {"records": records}


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [record for record in records if record["status"] == "ok"]
    masks = [timing for record in successful for timing in record["maskgen_us"]]
    statuses = {
        name: sum(record["status"] == name for record in records)
        for name in ("ok", "rejected", "error")
    }
    return {
        "records": len(records),
        "statuses": statuses,
        "compile_ms": distribution(record["compile_ms"] for record in successful),
        "maskgen_us_per_call": distribution(masks),
        "e2e_ms": distribution(record["e2e_ms"] for record in successful),
    }


def paired_summary(engine_runs: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if set(engine_runs) != set(ENGINE_NAMES):
        return None
    maps = {
        name: {record["sample_id"]: record for record in result["records"]}
        for name, result in engine_runs.items()
    }
    paired_ids = sorted(
        sample_id
        for sample_id in maps["xgrammar"].keys() & maps["llguidance"].keys()
        if maps["xgrammar"][sample_id]["status"] == "ok"
        and maps["llguidance"][sample_id]["status"] == "ok"
        and maps["xgrammar"][sample_id]["mask_calls"]
        == maps["llguidance"][sample_id]["mask_calls"]
    )
    summaries: dict[str, Any] = {}
    for name in ENGINE_NAMES:
        records = [maps[name][sample_id] for sample_id in paired_ids]
        masks = [timing for record in records for timing in record["maskgen_us"]]
        summaries[name] = {
            "compile_ms": distribution(record["compile_ms"] for record in records),
            "maskgen_us_per_call": distribution(masks),
            "e2e_ms": distribution(record["e2e_ms"] for record in records),
        }
    speedup: dict[str, Any] = {}
    for metric in ("compile_ms", "maskgen_us_per_call", "e2e_ms"):
        speedup[metric] = {}
        for statistic in ("mean", "p50", "p90"):
            left = summaries["llguidance"][metric][statistic]
            right = summaries["xgrammar"][metric][statistic]
            speedup[metric][statistic] = (
                left / right if left is not None and right else None
            )
    return {
        "records": len(paired_ids),
        "requirement": "both engines accepted the full path with the same Mask call count",
        "engines": summaries,
        "llguidance_over_xgrammar": speedup,
    }


def run_suite(config: dict[str, Any]) -> dict[str, Any]:
    started_at = utc_now()
    selected_workloads = config["workloads"]
    selected_tokenizers = config["tokenizers"]
    selected_engines = config["engines"]
    raw: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        workload: {
            tokenizer: {engine: {"records": []} for engine in selected_engines}
            for tokenizer in selected_tokenizers
        }
        for workload in selected_workloads
    }
    with tempfile.TemporaryDirectory(prefix="xgrammar-benchmark-") as temp_text:
        temp = Path(temp_text)
        config_path = temp / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        for round_index in range(config["rounds"]):
            engine_order = (
                selected_engines
                if round_index % 2 == 0
                else list(reversed(selected_engines))
            )
            offset = round_index % len(selected_tokenizers)
            tokenizer_order = (
                selected_tokenizers[offset:] + selected_tokenizers[:offset]
            )
            for tokenizer_index, tokenizer in enumerate(tokenizer_order):
                for workload_index, workload in enumerate(selected_workloads):
                    order = (
                        engine_order
                        if (tokenizer_index + workload_index) % 2 == 0
                        else list(reversed(engine_order))
                    )
                    for engine in order:
                        print(
                            f"round {round_index + 1}/{config['rounds']} "
                            f"{tokenizer} {workload} {engine}",
                            flush=True,
                        )
                        output = temp / (
                            f"{round_index}-{tokenizer}-{workload}-{engine}.json"
                        )
                        subprocess.run(
                            [
                                sys.executable,
                                str(SCRIPT),
                                "--_worker",
                                str(config_path),
                                str(output),
                                engine,
                                tokenizer,
                                workload,
                                str(round_index),
                            ],
                            check=True,
                            cwd=ROOT,
                        )
                        result = json.loads(output.read_text(encoding="utf-8"))
                        raw[workload][tokenizer][engine]["records"].extend(
                            result["records"]
                        )

    results: dict[str, Any] = {}
    for workload, tokenizer_runs in raw.items():
        results[workload] = {
            "tokenizers": {
                tokenizer: {
                    "engines": {
                        engine: summarize_records(run["records"])
                        for engine, run in engine_runs.items()
                    },
                    "paired": paired_summary(engine_runs),
                    "samples": {
                        engine: run["records"] for engine, run in engine_runs.items()
                    },
                }
                for tokenizer, engine_runs in tokenizer_runs.items()
            }
        }
    tokenizer_manifest = json.loads(
        (RESOURCES / "models" / "manifest.json").read_text(encoding="utf-8")
    )
    return {
        "format_version": 2,
        "started_at": started_at,
        "finished_at": utc_now(),
        "config": config,
        "metric_contract": {
            "compile_ms": "grammar/schema compilation only",
            "maskgen_us_per_call": "fill_next_token_bitmask only; token membership and consume are excluded",
            "e2e_ms": "compile_ms + sum(mask generation time) for one record",
            "statistics": "pooled measured records/calls across rounds; linear-interpolated p50/p90",
        },
        "hardware": {
            "cpu_model": read_cpu_model(),
            "logical_cpu_count": os.cpu_count(),
            "cpu_affinity": (
                sorted(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity")
                else None
            ),
            "platform": platform.platform(),
        },
        "packages": {
            name: package_identity(name)
            for name in ("xgrammar", "llguidance", "transformers", "torch")
        },
        "resources": {
            "selected_sha256": sha256_tree(RESOURCES / "selected"),
            "schema_1020_sha256": sha256_file(RESOURCES / "schema-1020.json"),
            "tokenizers": {
                name: {
                    **tokenizer_manifest["tokenizers"][name],
                    "sha256": sha256_tree(TOKENIZERS[name]),
                }
                for name in selected_tokenizers
            },
            "tokenizer_manifest_sha256": sha256_file(
                RESOURCES / "models" / "manifest.json"
            ),
        },
        "workloads": results,
    }


def parse_csv(value: str, allowed: tuple[str, ...]) -> list[str]:
    if value == "all":
        return list(allowed)
    selected = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(selected) - set(allowed))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown values: {', '.join(unknown)}")
    return selected


def make_config(
    workloads: str,
    tokenizers: str,
    engines: str,
    rounds: int,
    threads: int,
    compilation_mode: str,
    cache: str,
    max_items: int,
    large_functions: int,
    large_trials: int,
    seed: int,
) -> dict[str, Any]:
    if rounds < 1 or threads < 1 or max_items < 0:
        raise ValueError(
            "rounds/threads must be positive and max-items must be non-negative"
        )
    if compilation_mode not in ("dynamic", "eager"):
        raise ValueError("compilation-mode must be dynamic or eager")
    if cache not in ("enabled", "disabled"):
        raise ValueError("cache must be enabled or disabled")
    if large_functions < 1 or large_trials < 1:
        raise ValueError("large-functions and large-trials must be positive")
    return {
        "workloads": parse_csv(workloads, WORKLOAD_NAMES),
        "tokenizers": parse_csv(tokenizers, TOKENIZER_NAMES),
        "engines": parse_csv(engines, ENGINE_NAMES),
        "rounds": rounds,
        "threads": threads,
        "compilation_mode": compilation_mode,
        "cache": cache,
        "max_items": max_items,
        "large_functions": large_functions,
        "large_trials": large_trials,
        "seed": seed,
    }


def write_result(result: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"RESULT={output}")


def print_summary(result: dict[str, Any]) -> None:
    print(
        "\nworkload             tokenizer          engine       metric                 mean          p50          p90"
    )
    print("-" * 110)
    for workload, workload_result in result["workloads"].items():
        for tokenizer, tokenizer_result in workload_result["tokenizers"].items():
            for engine, summary in tokenizer_result["engines"].items():
                for metric in ("compile_ms", "maskgen_us_per_call", "e2e_ms"):
                    values = summary[metric]
                    print(
                        f"{workload:20} {tokenizer:18} {engine:12} {metric:21} "
                        f"{values['mean'] or 0:12.3f} {values['p50'] or 0:12.3f} "
                        f"{values['p90'] or 0:12.3f}"
                    )
    tokenizer_results = [
        tokenizer_result
        for workload in result["workloads"].values()
        for tokenizer_result in workload["tokenizers"].values()
    ]
    if all(item["paired"] is not None for item in tokenizer_results):
        print("\npaired llguidance/xgrammar speedup (higher favors XGrammar)")
        print(
            "workload             tokenizer          metric                 mean          p50          p90"
        )
        print("-" * 98)
        for workload, workload_result in result["workloads"].items():
            for tokenizer, tokenizer_result in workload_result["tokenizers"].items():
                speedups = tokenizer_result["paired"][
                    "llguidance_over_xgrammar"
                ]
                for metric, values in speedups.items():
                    print(
                        f"{workload:20} {tokenizer:18} {metric:21} "
                        f"{values['mean'] or 0:12.3f} "
                        f"{values['p50'] or 0:12.3f} {values['p90'] or 0:12.3f}"
                    )


def local_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", default="all")
    parser.add_argument("--tokenizers", default="all")
    parser.add_argument("--engines", default="all")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--compilation-mode", choices=("dynamic", "eager"), default="dynamic"
    )
    parser.add_argument("--cache", choices=("enabled", "disabled"), default="disabled")
    parser.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="smoke-test limit per non-large workload; 0 is full",
    )
    parser.add_argument("--large-functions", type=int, default=400)
    parser.add_argument("--large-trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = make_config(
        args.workloads,
        args.tokenizers,
        args.engines,
        args.rounds,
        args.threads,
        args.compilation_mode,
        args.cache,
        args.max_items,
        args.large_functions,
        args.large_trials,
        args.seed,
    )
    output = (
        args.output
        or RESULTS / f"local-{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    )
    result = run_suite(config)
    print_summary(result)
    write_result(result, output)


def worker_main() -> None:
    if len(sys.argv) != 8:
        raise SystemExit(
            "worker usage: --_worker CONFIG OUTPUT ENGINE TOKENIZER WORKLOAD ROUND"
        )
    config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    result = run_workload(
        sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]), config
    )
    Path(sys.argv[3]).write_text(json.dumps(result), encoding="utf-8")


# Modal evaluates this module locally, uploads this file/resources, then executes the same suite.
try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    _wheel = os.environ.get("XGRAMMAR_BENCH_WHEEL")
    _image = (
        # The archived optimal wheel was built against glibc 2.38. Use a
        # current Debian runtime so the exact wheel can be evaluated unchanged.
        modal.Image.from_registry("python:3.12-slim-trixie")
        .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install(
            "llguidance==1.8.0",
            "apache-tvm-ffi>=0.1.9",
            "numpy==1.26.4",
            "pydantic",
            "sentencepiece",
            "tiktoken",
            "tokenizers==0.22.2",
            "transformers==4.57.6",
        )
    )
    if _wheel:
        _wheel_path = Path(_wheel).expanduser().resolve()
        if not _wheel_path.is_file():
            raise FileNotFoundError(
                f"XGRAMMAR_BENCH_WHEEL does not exist: {_wheel_path}"
            )
        _remote_wheel = f"/benchmark/{_wheel_path.name}"
        _image = _image.add_local_file(
            _wheel_path, _remote_wheel, copy=True
        ).run_commands(f"python -m pip install --no-deps {_remote_wheel}")
    _image = _image.add_local_file(
        Path(__file__), "/benchmark/benchmark.py"
    ).add_local_dir(RESOURCES, "/benchmark/resources")

    app = modal.App("xgrammar-standalone-benchmark")
    _volume = modal.Volume.from_name(
        "xgrammar-standalone-benchmark", create_if_missing=True
    )

    @app.function(
        image=_image,
        cpu=(16.0, 16.0),
        memory=65536,
        timeout=21600,
        max_containers=1,
        volumes={"/results": _volume},
    )
    def modal_benchmark(config: dict[str, Any], run_id: str) -> dict[str, Any]:
        result = run_suite(config)
        remote = Path("/results") / f"{run_id}.json"
        write_result(result, remote)
        _volume.commit()
        compact = {**result, "workloads": {}}
        for name, workload in result["workloads"].items():
            compact["workloads"][name] = {"tokenizers": {}}
            for tokenizer, tokenizer_result in workload["tokenizers"].items():
                compact["workloads"][name]["tokenizers"][tokenizer] = {
                    key: value
                    for key, value in tokenizer_result.items()
                    if key != "samples"
                }
        compact["remote_full_result"] = str(remote)
        return compact

    @app.local_entrypoint()
    def modal_main(
        workloads: str = "all",
        tokenizers: str = "all",
        engines: str = "all",
        rounds: int = 1,
        threads: int = 8,
        compilation_mode: str = "dynamic",
        cache: str = "disabled",
        max_items: int = 0,
        large_functions: int = 400,
        large_trials: int = 3,
        seed: int = 42,
    ) -> None:
        if not _wheel:
            raise RuntimeError(
                "Modal runs require XGRAMMAR_BENCH_WHEEL to identify the exact "
                "XGrammar build"
            )
        config = make_config(
            workloads,
            tokenizers,
            engines,
            rounds,
            threads,
            compilation_mode,
            cache,
            max_items,
            large_functions,
            large_trials,
            seed,
        )
        run_id = f"benchmark-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        result = modal_benchmark.remote(config, run_id)
        print_summary(result)
        write_result(result, RESULTS / f"modal-{run_id}.json")
        print(
            f"FULL_RESULT_VOLUME=xgrammar-standalone-benchmark:{result['remote_full_result']}"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_worker":
        worker_main()
    else:
        local_main()

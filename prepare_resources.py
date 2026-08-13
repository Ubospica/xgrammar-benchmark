#!/usr/bin/env python3
"""Build the standalone benchmark resources from the two checked-out corpora."""

import gzip
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "resources"


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def synth(schema):
    if not isinstance(schema, dict):
        return None
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    for key in ("oneOf", "anyOf"):
        if schema.get(key):
            return synth(schema[key][0])
    if schema.get("allOf"):
        merged = {}
        for part in schema["allOf"]:
            if isinstance(part, dict):
                merged.update(part)
        merged.update({k: v for k, v in schema.items() if k != "allOf"})
        return synth(merged)
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), t[0])
    if t is None:
        t = "object" if "properties" in schema else "string"
    if t == "null":
        return None
    if t == "string":
        if "default" in schema:
            return schema["default"]
        n = max(1, int(schema.get("minLength", 1)))
        return "x" * n
    if t == "integer":
        value = int(schema.get("minimum", schema.get("exclusiveMinimum", 0)))
        if "exclusiveMinimum" in schema:
            value += 1
        return value
    if t == "number":
        value = float(schema.get("minimum", schema.get("exclusiveMinimum", 0.5)))
        if "exclusiveMinimum" in schema:
            value += 1
        return value
    if t == "boolean":
        return True
    if t == "array":
        n = max(1, int(schema.get("minItems", 1)))
        return [synth(schema.get("items", {})) for _ in range(n)]
    if t == "object":
        props = schema.get("properties", {})
        required = schema.get("required", list(props))
        return {key: synth(props[key]) for key in required if key in props}
    return "x"


def schema_split(task_id: str) -> str:
    if "---" in task_id:
        return task_id.split("---", 1)[0]
    match = re.match(r"(.+?)_\d+\.json$", task_id)
    return match.group(1) if match else task_id


def distribution(values: list[int]) -> dict:
    ordered = sorted(values)
    pick = lambda q: ordered[max(0, math.ceil(q * len(ordered)) - 1)]
    return {
        "n": len(values),
        "bytes_avg": round(statistics.mean(values), 1),
        "bytes_p50": pick(0.5),
        "bytes_p90": pick(0.9),
    }


def stratified_sample(groups: dict[str, list[dict]], total: int, seed: int) -> tuple[list[dict], dict]:
    population = sum(len(group) for group in groups.values())
    exact = {name: total * len(group) / population for name, group in groups.items()}
    counts = {name: max(1, math.floor(value)) for name, value in exact.items()}
    while sum(counts.values()) < total:
        name = max(groups, key=lambda key: (exact[key] - counts[key], len(groups[key])))
        counts[name] += 1
    while sum(counts.values()) > total:
        candidates = [name for name in groups if counts[name] > 1]
        name = min(candidates, key=lambda key: (exact[key] - counts[key], -len(groups[key])))
        counts[name] -= 1

    sampled, strata = [], {}
    for name, group in sorted(groups.items()):
        n = counts[name]
        ordered = sorted(
            group,
            key=lambda row: (len(json.dumps(row["schema"], ensure_ascii=False)), row["id"]),
        )
        rng = random.Random(f"{seed}:{name}:{total}")
        chosen = []
        for index in range(n):
            lo = index * len(ordered) // n
            hi = (index + 1) * len(ordered) // n
            chosen.append(ordered[rng.randrange(lo, hi)])
        sampled.extend(chosen)
        strata[name] = {"population": len(group), "sample": len(chosen)}
    sampled.sort(key=lambda row: row["id"])
    return sampled, strata


def build_jsonschemabench() -> None:
    src = ROOT / "jsonschemabench" / "maskbench" / "data"
    rows = []
    for path in sorted(src.glob("*.json")):
        data = json.loads(path.read_text())
        valid = [t["data"] for t in data.get("tests", []) if t.get("valid")]
        if not valid:
            continue
        rows.append(
            {
                "id": path.name,
                "schema": data["schema"],
                "valid": valid,
                "invalid": [t["data"] for t in data.get("tests", []) if not t.get("valid")],
            }
        )

    groups = defaultdict(list)
    for row in rows:
        groups[schema_split(row["id"])].append(row)
    sampled, strata = stratified_sample(groups, 977, 42)
    ordered = sorted(
        rows,
        key=lambda row: (len(json.dumps(row["schema"], ensure_ascii=False)), row["id"]),
    )
    quick = []
    quick_rng = random.Random("42:global-size-quantiles:40")
    for index in range(40):
        lo = index * len(ordered) // 40
        hi = (index + 1) * len(ordered) // 40
        quick.append(ordered[quick_rng.randrange(lo, hi)])
    decile_representatives = list(range(2, 40, 4))
    quick = [quick[index] for index in decile_representatives] + [
        row for index, row in enumerate(quick) if index not in decile_representatives
    ]
    quick_counts = defaultdict(int)
    for row in quick:
        quick_counts[schema_split(row["id"])] += 1
    quick_strata = {
        name: {"population": len(group), "sample": quick_counts[name]}
        for name, group in sorted(groups.items())
    }

    with gzip.open(OUT / "jsonschemabench_sample.jsonl.gz", "wt", encoding="utf-8") as out:
        for row in sampled:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    with gzip.open(OUT / "jsonschemabench_quick.jsonl.gz", "wt", encoding="utf-8") as out:
        for row in quick:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    size = lambda row: len(json.dumps(row["schema"], ensure_ascii=False))
    dump_json(
        OUT / "sampling_manifest.json",
        {
            "seed": 42,
            "fraction": 0.10,
            "method": "proportional source-stratified sample; one deterministic random draw per within-source schema-size quantile bucket",
            "jsonschemabench": {
                "population": distribution([size(row) for row in rows]),
                "sample": distribution([size(row) for row in sampled]),
                "strata": strata,
            },
            "jsonschemabench_quick": {
                "population": distribution([size(row) for row in rows]),
                "sample": distribution([size(row) for row in quick]),
                "method": "one deterministic random draw from each of 40 global schema-size quantile buckets",
                "strata": quick_strata,
            },
            "xgrammar_benchmark": {
                "population_reps_per_scale_mode": 100,
                "sample_reps_per_scale_mode": 10,
                "scales": [1, 2, 5, 10, 20, 50, 100, 200, 400],
                "modes": ["cold", "warm"],
            },
        },
    )
    print(f"jsonschemabench: quick {len(quick)}, extended {len(sampled)}, population {len(rows)}")


def build_xgrammar_benchmark() -> list[dict]:
    src = ROOT / "xgrammar_benchmark" / "20260722-200729" / "functions_clean.jsonl"
    funcs = []
    with gzip.open(OUT / "xgrammar_benchmark.jsonl.gz", "wt", encoding="utf-8") as out:
        for line in src.read_text().splitlines():
            f = json.loads(line)
            row = {
                "name": f["name"],
                "description": f.get("description", ""),
                "schema": f["json_schema"],
                "value": synth(f["json_schema"]),
            }
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            funcs.append(row)
    print(f"xgrammar_benchmark: {len(funcs)} functions")
    return funcs


def build_fixed_cases(funcs: list[dict]) -> None:
    # A realistic 30 KB Kubernetes CRD schema (roughly JSONSchemaBench p98 by
    # serialized size) that is accepted, including its tests, by both engines.
    large = ROOT / "jsonschemabench" / "maskbench" / "data" / "Kubernetes---kb_721_Normalized.json"
    data = json.loads(large.read_text())
    dump_json(
        OUT / "large_json_schema.json",
        {
            "source": large.name,
            "schema": data["schema"],
            "valid": [t["data"] for t in data["tests"] if t["valid"]],
            "invalid": [t["data"] for t in data["tests"] if not t["valid"]],
        },
    )
    dump_json(
        OUT / "small_json_schema.json",
        {
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "age": {"type": "integer", "minimum": 0},
                    "active": {"type": "boolean"},
                },
                "required": ["name", "active"],
                "additionalProperties": False,
            },
            "valid": [{"name": "Ada", "age": 37, "active": True}],
            "invalid": [{"name": "", "active": True}, {"name": "Ada", "extra": 1, "active": True}],
        },
    )
    dump_json(
        OUT / "small_structural_tag.json",
        {
            "tags": [
                {
                    "name": "get_weather",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city", "unit"],
                        "additionalProperties": False,
                    },
                    "value": {"city": "Paris", "unit": "celsius"},
                }
            ],
            "trajectory_indices": [0],
        },
    )
    chosen, seen = [], set()
    for func in funcs:
        if func["name"] not in seen:
            chosen.append(func)
            seen.add(func["name"])
        if len(chosen) == 200:
            break
    assert len(chosen) == 200
    dump_json(
        OUT / "large_structural_tag_200.json",
        {
            "tags": [{k: f[k] for k in ("name", "schema", "value")} for f in chosen],
            "trajectory_indices": [0, 13, 26, 39, 52, 65, 78, 91, 104, 117, 130, 143, 156, 169, 182],
            "parallel_indices": [[1, 21], [41, 61], [81, 101], [121, 141]],
        },
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_jsonschemabench()
    funcs = build_xgrammar_benchmark()
    build_fixed_cases(funcs)


if __name__ == "__main__":
    main()

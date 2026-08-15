# Standalone benchmark

This directory contains one benchmark entry point and all frozen inputs/tokenizers it needs.
It measures XGrammar and llguidance on six workloads with each of three tokenizers:

- GPT-OSS: `openai/gpt-oss-20b`
- Kimi K3: `moonshotai/Kimi-K3`
- DeepSeek V4 Pro: `deepseek-ai/DeepSeek-V4-Pro`

- `structural-large`, `structural-small`
- `jsonschema-large`, `jsonschema-small`
- `tool-dataset`: all 3,412 frozen tool definitions
- `schema-dataset`: the frozen 1,020-schema corpus

The completed GPT-OSS/Kimi K3/DeepSeek V4 Pro run, including mean/P50/P90 results and
long-tail analysis, is documented in
[`benchmark-results-gpt-oss-kimi-k3-deepseek-v4-pro.md`](benchmark-results-gpt-oss-kimi-k3-deepseek-v4-pro.md).

For each engine/workload/tokenizer combination, the JSON result reports `mean`, `p50`, and `p90`
for:

- `compile_ms`
- `maskgen_us_per_call` (`fill_next_token_bitmask` only)
- `e2e_ms` (`compile_ms + sum(mask generation time)`)

The paired table keeps only records for which both engines accept the full fixed path and execute
the same number of Mask calls. Excluded/rejected/error counts remain visible.
Each engine/workload/round runs in a fresh subprocess so one engine cannot populate the other's
Python or native runtime state.

## Local

Use an environment containing the XGrammar wheel to evaluate plus the dependencies listed in the
Modal image in `benchmark.py`.

```bash
cd /home/yixind/xgrammar/tmp/2026-08-10-enhance-speed-1/standalone-benchmark
python benchmark.py --rounds 3 --threads 32
```

Fast smoke test:

```bash
python benchmark.py \
  --tokenizers gpt-oss,kimi-k3,deepseek-v4-pro \
  --workloads structural-small,jsonschema-small,tool-dataset,schema-dataset \
  --max-items 2 --large-functions 10 --large-trials 1
```

## Modal

The Modal image installs the latest llguidance version selected for this run (`1.8.0`). Modal runs
require an exact XGrammar wheel, supplied with
`XGRAMMAR_BENCH_WHEEL` when Modal builds the image:

```bash
cd /home/yixind/xgrammar/tmp/2026-08-10-enhance-speed-1/standalone-benchmark
XGRAMMAR_BENCH_WHEEL=/absolute/path/to/xgrammar.whl \
  modal run benchmark.py --rounds 3 --threads 32
```

The compact result is written under `results/`. The full result, including per-record samples, is
stored in the `xgrammar-standalone-benchmark` Modal Volume; the command prints its exact path.

## Configuration and interpretation

- Default XGrammar mode is dynamic compilation with its compiler cache disabled. Both are explicit
  switches: `--compilation-mode dynamic|eager` and `--cache enabled|disabled`.
- Every run records the CPU, affinity, package versions, configuration, and resource hashes.
- The frozen tokenizer manifest records immutable upstream revisions; the result also records a
  content hash for every selected tokenizer directory.
- It also records the imported module and native-library SHA-256, so two wheels that share the same
  version string remain distinguishable.
- Local and Modal numbers must not be merged unless hardware and configuration match.
- This is a latency/performance benchmark, not a JSON Schema standards-conformance oracle. The two
  engines may implement different accepted languages; paired results only remove obvious path/count
  mismatches, not every possible semantic difference.
- P50/P90 are pooled over measured records (compile/E2E) or Mask calls (Mask generation), not
  percentiles of per-round averages.
- The `000-warmup`/first designated records are intentionally included, matching the historical
  four-workload convention that counted warm-up records.

## Generality

The benchmark is optimization-agnostic: it only uses public runtime APIs and never checks a commit,
patch name, or internal optimization. It is intentionally not an old-version compatibility layer.
It targets the current XGrammar 0.2.5 API used by this task; any wheel with that API can be selected,
and its exact native-library hash is recorded. A future API-breaking release may require a small
adapter update. Dynamic/eager compilation and cache on/off are explicit benchmark configuration,
so results must only be compared when those switches and the recorded hardware/resources match.

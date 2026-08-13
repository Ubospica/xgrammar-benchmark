# llguidance vs xgrammar: six-case benchmark

This directory includes reduced copies of the JSONSchemaBench and BFCL resources.
The runner uses Hugging Face `AutoTokenizer.from_pretrained` with
`Qwen/Qwen3-4B-Instruct-2507` by default and never downloads model weights.
For an offline run, pass `--tokenizer ./resources/tokenizer` to use the bundled
snapshot of that same tokenizer.

## Run

```bash
./run.sh
```

The default run executes:

- 10 JSONSchemaBench tasks spanning all ten schema-size deciles (from a
  deterministic 40-bucket resource);
- one BFCL round for every scale and mode (9 scales x cold/warm = 18 tasks);
- 1 cold run of each of the four fixed cases.

This is the quick default. For the larger stratified run, use
`--jsonschemabench-resource sample --xgrammar-reps 10 --fixed-repetitions 100`.

llguidance is pinned to 1.8.0. By default, `run.sh` uses an importable local
xgrammar installation; set `XGRAMMAR_WHEEL=/path/to/xgrammar.whl` to install a
specific wheel into the local virtual environment.

Each task is accepted into statistics only when the exact token trajectories
pass both engines. Compile time includes schema/tag lowering and compiled
matcher creation. Mask time is the sum of mask-generation calls for all valid
trajectories. E2E is `compile + mask`; tokenizer construction, IPC, reset,
correctness checks, and token consumption are excluded. Reports contain avg,
p50, and p90. Raw paired measurements and exclusions are retained beside them.

Useful development options:

```bash
./run.sh --jsonschemabench-limit 10 --xgrammar-benchmark-limit 10 \
  --fixed-repetitions 2
```

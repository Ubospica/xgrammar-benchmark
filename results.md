# xgrammar 0.2.6rc2 vs. llguidance 1.8.0

## Performance benchmark summary

**Headline result:** On heavier constrained-generation tasks where llguidance requires roughly 262–352 ms, xgrammar completes the same constraint processing in approximately 109–124 ms. This is a consistent **2.40–2.84x speedup** across GPT-OSS, Kimi K3, and DeepSeek V4 Pro tokenizers.

xgrammar and llguidance were compared on six constrained-generation workloads using three production-scale tokenizers: GPT-OSS, Kimi K3, and DeepSeek V4 Pro.

In this benchmark, **xgrammar was faster in all 162 measured aggregate comparisons** across compilation, token-mask generation, and constraint-processing end-to-end time. The 162 comparisons cover all 18 workload/tokenizer configurations at mean, P50, and P90.

Key results:

- **Mean compilation speedup:** 1.56x to 5.18x
- **Mean token-mask speedup:** 1.14x to 4.40x
- **Mean constraint-processing speedup:** 1.20x to 2.84x
- **P50 constraint-processing speedup:** 1.62x to 2.77x
- **P90 constraint-processing speedup:** 1.24x to 2.77x

These results show a consistent xgrammar performance advantage across structural constraints, JSON Schema workloads, tool definitions, and a diverse 1,020-schema corpus.

## Mean results

Speedup is defined as:

> llguidance time / xgrammar time

A value above 1.00x means xgrammar is faster. Constraint-processing time is compilation plus all token-mask generation calls for one benchmark record; it does not include model inference.

| Workload | Tokenizer | Compile speedup | Mask speedup | Constraint time, ms (xgrammar / llguidance) | Constraint speedup |
|---|---|---:|---:|---:|---:|
| Structural, large | GPT-OSS | 2.01x | 4.40x | 123.84 / 351.62 | 2.84x |
| Structural, large | Kimi K3 | 1.76x | 4.37x | 111.80 / 299.16 | 2.68x |
| Structural, large | DeepSeek V4 Pro | 1.90x | 3.33x | 109.42 / 262.10 | 2.40x |
| Structural, small | GPT-OSS | 4.61x | 2.03x | 6.49 / 14.17 | 2.18x |
| Structural, small | Kimi K3 | 4.72x | 2.06x | 5.62 / 12.53 | 2.23x |
| Structural, small | DeepSeek V4 Pro | 4.82x | 1.67x | 5.36 / 10.02 | 1.87x |
| JSON Schema, large | GPT-OSS | 1.93x | 1.66x | 11.74 / 21.95 | 1.87x |
| JSON Schema, large | Kimi K3 | 1.68x | 1.35x | 10.30 / 16.65 | 1.62x |
| JSON Schema, large | DeepSeek V4 Pro | 1.84x | 1.36x | 11.24 / 19.40 | 1.73x |
| JSON Schema, small | GPT-OSS | 1.61x | 1.26x | 5.02 / 6.58 | 1.31x |
| JSON Schema, small | Kimi K3 | 1.74x | 1.26x | 5.06 / 6.68 | 1.32x |
| JSON Schema, small | DeepSeek V4 Pro | 1.73x | 1.54x | 3.90 / 6.13 | 1.57x |
| Tool dataset | GPT-OSS | 4.81x | 1.94x | 6.60 / 13.83 | 2.09x |
| Tool dataset | Kimi K3 | 5.18x | 2.00x | 5.68 / 12.42 | 2.19x |
| Tool dataset | DeepSeek V4 Pro | 4.99x | 1.61x | 5.46 / 9.93 | 1.82x |
| Schema dataset (1,020) | GPT-OSS | 1.65x | 1.14x | 13.53 / 16.26 | 1.20x |
| Schema dataset (1,020) | Kimi K3 | 1.56x | 1.19x | 11.51 / 14.24 | 1.24x |
| Schema dataset (1,020) | DeepSeek V4 Pro | 1.63x | 1.15x | 10.73 / 13.03 | 1.21x |

## P50 results

| Workload | Tokenizer | Compile speedup | Mask speedup | Constraint time, ms (xgrammar / llguidance) | Constraint speedup |
|---|---|---:|---:|---:|---:|
| Structural, large | GPT-OSS | 1.96x | 4.10x | 124.88 / 346.43 | 2.77x |
| Structural, large | Kimi K3 | 1.78x | 2.82x | 111.06 / 295.53 | 2.66x |
| Structural, large | DeepSeek V4 Pro | 1.91x | 3.54x | 109.07 / 262.13 | 2.40x |
| Structural, small | GPT-OSS | 5.44x | 2.42x | 6.10 / 13.97 | 2.29x |
| Structural, small | Kimi K3 | 5.38x | 1.58x | 5.40 / 12.39 | 2.29x |
| Structural, small | DeepSeek V4 Pro | 5.38x | 2.35x | 5.13 / 9.89 | 1.93x |
| JSON Schema, large | GPT-OSS | 1.87x | 2.63x | 11.74 / 21.41 | 1.82x |
| JSON Schema, large | Kimi K3 | 1.68x | 2.29x | 10.31 / 16.68 | 1.62x |
| JSON Schema, large | DeepSeek V4 Pro | 1.84x | 1.94x | 11.22 / 19.35 | 1.72x |
| JSON Schema, small | GPT-OSS | 2.49x | 2.71x | 1.63 / 2.84 | 1.74x |
| JSON Schema, small | Kimi K3 | 2.58x | 2.65x | 1.42 / 2.63 | 1.85x |
| JSON Schema, small | DeepSeek V4 Pro | 2.59x | 2.58x | 1.34 / 2.67 | 1.99x |
| Tool dataset | GPT-OSS | 5.03x | 2.19x | 6.21 / 13.82 | 2.22x |
| Tool dataset | Kimi K3 | 5.24x | 1.54x | 5.49 / 12.43 | 2.26x |
| Tool dataset | DeepSeek V4 Pro | 5.15x | 2.24x | 5.19 / 9.89 | 1.91x |
| Schema dataset (1,020) | GPT-OSS | 2.12x | 2.41x | 1.65 / 2.95 | 1.79x |
| Schema dataset (1,020) | Kimi K3 | 2.26x | 2.31x | 1.45 / 2.58 | 1.78x |
| Schema dataset (1,020) | DeepSeek V4 Pro | 2.23x | 2.10x | 1.37 / 2.66 | 1.94x |

## P90 results

| Workload | Tokenizer | Compile speedup | Mask speedup | Constraint time, ms (xgrammar / llguidance) | Constraint speedup |
|---|---|---:|---:|---:|---:|
| Structural, large | GPT-OSS | 2.00x | 59.29x | 130.30 / 360.97 | 2.77x |
| Structural, large | Kimi K3 | 1.73x | 21.94x | 117.27 / 307.82 | 2.62x |
| Structural, large | DeepSeek V4 Pro | 1.89x | 23.93x | 110.90 / 265.78 | 2.40x |
| Structural, small | GPT-OSS | 4.50x | 1.96x | 7.26 / 14.68 | 2.02x |
| Structural, small | Kimi K3 | 4.43x | 2.28x | 6.48 / 12.83 | 1.98x |
| Structural, small | DeepSeek V4 Pro | 4.60x | 1.47x | 6.27 / 10.32 | 1.65x |
| JSON Schema, large | GPT-OSS | 1.81x | 1.91x | 14.03 / 25.42 | 1.81x |
| JSON Schema, large | Kimi K3 | 1.46x | 1.92x | 12.48 / 17.60 | 1.41x |
| JSON Schema, large | DeepSeek V4 Pro | 1.65x | 2.07x | 12.63 / 21.49 | 1.70x |
| JSON Schema, small | GPT-OSS | 1.61x | 2.17x | 7.14 / 9.46 | 1.33x |
| JSON Schema, small | Kimi K3 | 1.51x | 2.44x | 9.96 / 12.31 | 1.24x |
| JSON Schema, small | DeepSeek V4 Pro | 1.52x | 2.84x | 5.21 / 10.38 | 1.99x |
| Tool dataset | GPT-OSS | 4.17x | 1.97x | 7.88 / 14.30 | 1.81x |
| Tool dataset | Kimi K3 | 4.40x | 2.40x | 6.66 / 12.82 | 1.93x |
| Tool dataset | DeepSeek V4 Pro | 4.40x | 1.47x | 6.49 / 10.32 | 1.59x |
| Schema dataset (1,020) | GPT-OSS | 1.58x | 2.22x | 27.88 / 38.38 | 1.38x |
| Schema dataset (1,020) | Kimi K3 | 1.45x | 2.39x | 24.57 / 31.96 | 1.30x |
| Schema dataset (1,020) | DeepSeek V4 Pro | 1.56x | 1.87x | 22.44 / 32.68 | 1.46x |

## Test methodology

| Item | Configuration |
|---|---|
| Products | xgrammar 0.2.6rc2; llguidance 1.8.0 |
| Workloads | Structural large/small, JSON Schema large/small, tool dataset, 1,020-schema dataset |
| Tokenizers | GPT-OSS, Kimi K3, DeepSeek V4 Pro |
| Runs | 3 rounds |
| Execution | Same Modal container, 16 threads, position-balanced engine order |
| xgrammar mode | Dynamic compilation |
| Compiler cache | Disabled |
| Random seed | 42 |
| Paired records | 37,734 |
| Run date | August 16, 2026 |

The benchmark uses frozen workload inputs and tokenizer revisions. Results are pooled across the three rounds. Compile and constraint-processing percentiles are calculated across paired records; mask percentiles are calculated across all mask calls from those records.

The paired set includes only directly comparable records where the products completed the same fixed path with the same number of token-mask calls. This avoids reporting a speedup when the products performed different amounts of measured work.

## Metric definitions

- **Compile:** grammar or schema compilation only.
- **Mask:** one `fill_next_token_bitmask` call; token membership checks and token consumption are excluded.
- **Constraint-processing time:** compile time plus all mask-generation time for one record.
- **Mean, P50, and P90:** pooled statistics across the measured paired set.

## Interpretation and scope

- This benchmark isolates constrained-decoding engine work. It does not include model inference, tokenization, matcher construction, or full application request latency.
- Absolute latency depends on hardware and workload. All ratios compare the two products within the same run and environment.
- The largest individual result, 59.29x for one pooled P90 mask-generation comparison, reflects separation at that point in the call-time distributions; it should not be interpreted as a universal per-request speedup.
- Cache-disabled dynamic compilation is a deliberately controlled configuration. Production caching and reuse may change absolute times and relative performance.
- This is a performance comparison, not a standards-conformance or feature-coverage evaluation. Results should be generalized only to comparable workloads and configurations.

Within those boundaries, the result is clear: **xgrammar 0.2.6rc2 delivered lower measured latency than llguidance 1.8.0 in every reported workload, tokenizer, metric, and statistic.**

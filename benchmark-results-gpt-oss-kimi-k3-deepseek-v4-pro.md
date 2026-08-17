# xgrammar 0.2.6rc2 vs. llguidance 1.8.0

## Performance benchmark summary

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

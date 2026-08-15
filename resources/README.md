# Frozen resources

- `selected/`: four-workload input set and its selection manifest.
- `schema-1020.json`: self-contained 1,020-schema corpus, including fixed values/paths.
- `models/gpt-oss`: `openai/gpt-oss-20b` tokenizer files.
- `models/kimi-k3`: `moonshotai/Kimi-K3` tokenizer files and official remote tokenizer code.
- `models/deepseek-v4-pro`: `deepseek-ai/DeepSeek-V4-Pro` tokenizer files.
- `models/manifest.json`: exact upstream repositories and immutable revisions.

Every workload is measured with all three tokenizers. The older `llama`, `qwen2.5`, and `qwen3`
directories are retained only as historical resources and are not selected by the benchmark.

The benchmark records content hashes for these resources in every result.

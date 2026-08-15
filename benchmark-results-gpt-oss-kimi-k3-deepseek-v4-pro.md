# GPT-OSS、Kimi K3、DeepSeek V4 Pro tokenizer 基准报告

## 摘要

本次将 standalone benchmark 改为对每个 workload 分别使用 GPT-OSS、Kimi K3、DeepSeek V4 Pro 三套官方 tokenizer，并比较优化报告指定的最优 XGrammar 与运行时 PyPI 最新版 `llguidance==1.8.0`。正式配置为 3 轮、16 线程、XGrammar dynamic compilation、compiler cache disabled。

倍率统一定义为 `llguidance / XGrammar`，大于 1 表示 XGrammar 更快。核心结论不是“全面领先”：

- Structural Tag 表现稳定。三套 tokenizer 上，大型 workload 的 mean E2E 为 **2.052–2.377×**，小型 workload 为 **2.111–2.271×**；P50 结论一致。
- 完整 tool workload 也稳定领先，mean E2E 为 **2.049–2.371×**，P50 为 **2.021–2.304×**。
- 大型 JSON Schema 是混合结果：GPT-OSS 与 DeepSeek V4 Pro 的 mean E2E 分别为 **1.130×** 和 **1.314×**；Kimi K3 为 **0.991×**，基本持平、略慢。
- 小型 JSON Schema 的典型 P50 E2E 为 **1.139–1.406×**，但少数 XGrammar dynamic 首次 Mask 物化耗时达到 1.6–4.1 秒，使 mean E2E 倍率降至 **0.014–0.019×**。
- 完整 1,020-schema corpus 同样有严重长尾。P50 E2E 为 **0.972×、1.000×、1.239×**，但 mean 只有 **0.037–0.045×**；少数 case 的 XGrammar E2E 达 10–17 秒，而 llguidance 约几十毫秒。

因此，这个候选在 Structural Tag 和 tool workload 上有明确、可重复的优势；JSON Schema 的典型延迟多数有竞争力，但 dynamic 首次 Mask 长尾是必须继续解决的性能问题。mean、P50 和 P90 不能互相替代。

## 冻结的软件和 tokenizer 身份

### 引擎

| 项目 | 冻结值 |
|---|---|
| XGrammar 优化提交 | `bdcbc410e520b7e3eecb89a85359c617e3d4fa49` |
| XGrammar wheel | `../builds/final-candidate-v6/dist/xgrammar-0.2.5-cp312-cp312-linux_x86_64.whl` |
| Wheel SHA-256 | `862f020b3daed9d0679fe4f398e68947362a549d157ae60dcbbc53c0d44e09b4` |
| 远端 XGrammar 版本 | `0.2.5` |
| 远端 `libxgrammar_bindings.so` SHA-256 | `61bcc588c39ac97e09d2635973b2411a0c3ebce59b4821d326aa6bba5fd5b5de` |
| llguidance | `1.8.0`，2026-08-12 运行时经 PyPI 核实为最新版 |
| 远端 llguidance `_lib.abi3.so` SHA-256 | `613465418debf8e5975fc6e72db1f0d3e2515e7cd6e2f136d5d892616f739e99` |

XGrammar 候选来自 `detailed-optimization-report.md` 指定的最终提交和 final-candidate-v6 wheel。远端同时记录了 Python module 与 native library 的哈希，因此不会仅凭同为 `0.2.5` 的版本字符串混淆不同构建。

### Tokenizer

| 名称 | 官方仓库 | 固定 revision | 冻结目录 SHA-256 |
|---|---|---|---|
| GPT-OSS | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` | `2ab78e4cd574ccaf7d09212231d620a6003486f3f715b55a88a8d0f87f451b0f` |
| Kimi K3 | `moonshotai/Kimi-K3` | `9f62e4e9fffbd0a83ddd60e1c209d828994b3569` | `bd000f002acfcb8682672b90b2c2f9a8de9f3fa2a2c19e218bdeb0c1f01c90e3` |
| DeepSeek V4 Pro | `deepseek-ai/DeepSeek-V4-Pro` | `b5968e9190ef611bbf34a7229255be88a0e937c1` | `77348d92ad7e4eef1615c4f65b677bf1e8a0d79781f01a7b3878f64c485cfc86` |

Tokenizer manifest SHA-256 为 `2cd17b800b6b03f97a6918eeb0654f623f935628ef4c21d5bc484e531042bb19`。输入资源中，四类 selected workload 的集合哈希为 `68515595219c23e295f377c508de9cba5a030ce8ca6b2da823af44b1fe17ef25`，1,020-schema corpus 哈希为 `d50cccc9a043d75bfbaa1e1e8870c2aa98720bca03ce1a982e812ac4c1b4d57b`。

Kimi K3 的官方实现是基于 `tiktoken.Encoding` 的自定义 slow Hugging Face tokenizer。XGrammar 直接使用官方 wrapper；llguidance 的 HF adapter 只接受 fast tokenizer，因此 benchmark 从官方 wrapper 中取出同一个 `tiktoken.Encoding` 构造 llguidance tokenizer。英文、中文、emoji、JSON 和 Kimi special marker 的代表文本已验证 token ID 完全一致。

这个 bridge 有一个已知边界：llguidance 的 tiktoken trie 将字节 `0xff` 用作 special marker，导致单独的 invalid UTF-8 byte token（ID 187）在 llguidance 侧解码为空，而官方 Kimi tokenizer 解码为 `b'\xff'`。本次所有固定文本都是正常 UTF-8，不会产生原始 `0xff` 输入；该差异仍应视作适配限制，而不是宣称二者对所有可能字节流完全等价。

三套 tokenizer 都把 Structural Tag 的 `<tool_call>` 当作普通文本而非 special token，因此 llguidance 使用 `assume_special=False`，避免错误地套用 special-token 语义。

## 正式运行与统计口径

### 运行身份

| Run | 覆盖范围 | Modal app | CPU | 时间（UTC） |
|---|---|---|---|---|
| `benchmark-20260812T102753Z` | 六类 workload 的主全矩阵 | `ap-kPyL4AryHI1El48cNq0sih` | AMD EPYC 9V33X 96-Core Processor | 2026-08-12 10:27:55–11:19:24 |
| `benchmark-20260812T112201Z` | 修复 sample ID 后的完整 tool 补跑 | `ap-ZYudbuZq4TmcKgRFgLTB4r` | AMD EPYC 7V73X 64-Core Processor | 2026-08-12 11:22:04–11:33:26 |

两次运行均为 3 rounds、16 threads、dynamic compilation、cache disabled、seed 42。每个 engine/workload/round 在新 subprocess 中执行，运行顺序按轮次和 tokenizer/workload 交错，以降低进程内状态和固定顺序的影响。

两个 run 的 CPU 型号不同，因此本文只在**同一个 run 内**计算 XGrammar 与 llguidance 倍率，绝不把两台硬件的原始绝对延迟拼接比较。下文所有 tool 数字都来自第二次补跑；其他五类来自主 run。

指标定义如下：

- `compile_ms`：grammar/schema 编译时间。
- `maskgen_us_per_call`：只统计 `fill_next_token_bitmask`；不包含 token membership 与 consume。
- `e2e_ms`：一条 record 的 `compile_ms + 所有 Mask 调用时间`，不包含模型推理。
- paired 集合：两个引擎都接受完整固定路径，且 Mask 调用数相同的 record。
- mean/P50/P90：compile 与 E2E 在 paired records 上池化；Mask 在这些 records 的全部 Mask calls 上池化，百分位使用线性插值。

表中的 P50/P90 倍率是两个引擎对应池化百分位之比，不是逐样本倍率的 P50/P90，也不表示同一条请求在两个引擎中恰好同时位于该百分位。

## 结果

### Mean 倍率

| Workload | Tokenizer | Compile | Mask | E2E |
|---|---|---:|---:|---:|
| Structural large | GPT-OSS | 1.253× | 6.806× | 2.197× |
| Structural large | Kimi K3 | 1.304× | 7.749× | 2.377× |
| Structural large | DeepSeek V4 Pro | 1.257× | 7.256× | 2.052× |
| Structural small | GPT-OSS | 3.051× | 2.126× | 2.212× |
| Structural small | Kimi K3 | 3.215× | 2.177× | 2.271× |
| Structural small | DeepSeek V4 Pro | 3.585× | 1.940× | 2.111× |
| JSON large | GPT-OSS | 1.324× | 0.734× | 1.130× |
| JSON large | Kimi K3 | 1.201× | 0.505× | 0.991× |
| JSON large | DeepSeek V4 Pro | 1.527× | 0.756× | 1.314× |
| JSON small | GPT-OSS | 0.663× | 0.012× | 0.014× |
| JSON small | Kimi K3 | 1.346× | 0.012× | 0.015× |
| JSON small | DeepSeek V4 Pro | 1.077× | 0.015× | 0.019× |
| Tool（3,412/轮） | GPT-OSS | 3.350× | 2.178× | 2.279× |
| Tool（3,412/轮） | Kimi K3 | 3.535× | 2.254× | 2.371× |
| Tool（3,412/轮） | DeepSeek V4 Pro | 3.442× | 1.895× | 2.049× |
| Schema（1,020/轮） | GPT-OSS | 0.872× | 0.029× | 0.037× |
| Schema（1,020/轮） | Kimi K3 | 0.864× | 0.032× | 0.039× |
| Schema（1,020/轮） | DeepSeek V4 Pro | 0.912× | 0.035× | 0.045× |

### P50 倍率

| Workload | Tokenizer | Compile | Mask | E2E |
|---|---|---:|---:|---:|
| Structural large | GPT-OSS | 1.227× | 3.690× | 2.214× |
| Structural large | Kimi K3 | 1.100× | 2.644× | 2.269× |
| Structural large | DeepSeek V4 Pro | 1.241× | 3.786× | 2.094× |
| Structural small | GPT-OSS | 3.650× | 3.187× | 2.246× |
| Structural small | Kimi K3 | 3.703× | 2.008× | 2.300× |
| Structural small | DeepSeek V4 Pro | 3.895× | 3.329× | 2.068× |
| JSON large | GPT-OSS | 1.269× | 1.181× | 1.077× |
| JSON large | Kimi K3 | 1.182× | 1.024× | 0.975× |
| JSON large | DeepSeek V4 Pro | 1.503× | 1.848× | 1.306× |
| JSON small | GPT-OSS | 2.013× | 1.492× | 1.139× |
| JSON small | Kimi K3 | 1.825× | 1.557× | 1.175× |
| JSON small | DeepSeek V4 Pro | 1.859× | 2.308× | 1.406× |
| Tool（3,412/轮） | GPT-OSS | 3.585× | 3.241× | 2.257× |
| Tool（3,412/轮） | Kimi K3 | 3.682× | 2.047× | 2.304× |
| Tool（3,412/轮） | DeepSeek V4 Pro | 3.670× | 3.474× | 2.021× |
| Schema（1,020/轮） | GPT-OSS | 1.500× | 1.621× | 0.972× |
| Schema（1,020/轮） | Kimi K3 | 1.643× | 1.647× | 1.000× |
| Schema（1,020/轮） | DeepSeek V4 Pro | 1.590× | 2.018× | 1.239× |

### P90 倍率

| Workload | Tokenizer | Compile | Mask | E2E |
|---|---|---:|---:|---:|
| Structural large | GPT-OSS | 1.338× | 98.576× | 2.131× |
| Structural large | Kimi K3 | 1.499× | 83.667× | 2.545× |
| Structural large | DeepSeek V4 Pro | 1.376× | 88.388× | 2.119× |
| Structural small | GPT-OSS | 2.978× | 2.224× | 2.165× |
| Structural small | Kimi K3 | 3.007× | 2.419× | 2.192× |
| Structural small | DeepSeek V4 Pro | 3.866× | 1.650× | 2.145× |
| JSON large | GPT-OSS | 1.269× | 2.491× | 1.049× |
| JSON large | Kimi K3 | 1.051× | 2.117× | 0.830× |
| JSON large | DeepSeek V4 Pro | 1.408× | 2.380× | 1.189× |
| JSON small | GPT-OSS | 0.497× | 0.002× | 0.011× |
| JSON small | Kimi K3 | 0.915× | 0.003× | 0.014× |
| JSON small | DeepSeek V4 Pro | 0.798× | 0.003× | 0.014× |
| Tool（3,412/轮） | GPT-OSS | 2.846× | 2.228× | 2.187× |
| Tool（3,412/轮） | Kimi K3 | 2.889× | 2.473× | 2.250× |
| Tool（3,412/轮） | DeepSeek V4 Pro | 2.925× | 1.650× | 1.990× |
| Schema（1,020/轮） | GPT-OSS | 0.878× | 1.862× | 0.155× |
| Schema（1,020/轮） | Kimi K3 | 0.804× | 2.090× | 0.178× |
| Schema（1,020/轮） | DeepSeek V4 Pro | 0.863× | 1.668× | 0.180× |

Structural-large 的 P90 Mask 倍率很大，是因为 XGrammar 的池化 P90 仍很低，而 llguidance 在该百分位已进入高成本调用；应结合 E2E 和其他统计量解读，不能把这一项单独外推为每次调用的固定收益。

### Paired E2E 绝对延迟

每格为 `XGrammar / llguidance`，单位 ms。tool 行来自第二次 run，其余来自主 run。

| Workload | Tokenizer | Mean | P50 | P90 |
|---|---|---:|---:|---:|
| Structural large | GPT-OSS | 130.377 / 286.405 | 127.184 / 281.550 | 144.650 / 308.270 |
| Structural large | Kimi K3 | 104.768 / 249.029 | 104.299 / 236.661 | 106.446 / 270.860 |
| Structural large | DeepSeek V4 Pro | 106.919 / 219.348 | 105.390 / 220.679 | 109.673 / 232.447 |
| Structural small | GPT-OSS | 5.127 / 11.339 | 4.924 / 11.059 | 5.296 / 11.463 |
| Structural small | Kimi K3 | 4.396 / 9.982 | 4.300 / 9.888 | 4.615 / 10.118 |
| Structural small | DeepSeek V4 Pro | 3.990 / 8.422 | 3.860 / 7.984 | 4.140 / 8.879 |
| JSON large | GPT-OSS | 18.307 / 20.678 | 18.036 / 19.423 | 24.621 / 25.833 |
| JSON large | Kimi K3 | 13.466 / 13.347 | 13.440 / 13.109 | 17.645 / 14.646 |
| JSON large | DeepSeek V4 Pro | 13.685 / 17.979 | 13.567 / 17.722 | 17.602 / 20.927 |
| JSON small | GPT-OSS | 376.961 / 5.388 | 1.936 / 2.206 | 869.614 / 9.429 |
| JSON small | Kimi K3 | 335.051 / 4.991 | 1.645 / 1.933 | 663.073 / 9.385 |
| JSON small | DeepSeek V4 Pro | 248.115 / 4.634 | 1.440 / 2.026 | 599.878 / 8.159 |
| Tool（3,412/轮） | GPT-OSS | 6.120 / 13.949 | 6.148 / 13.876 | 6.575 / 14.377 |
| Tool（3,412/轮） | Kimi K3 | 5.365 / 12.722 | 5.412 / 12.472 | 5.768 / 12.975 |
| Tool（3,412/轮） | DeepSeek V4 Pro | 4.915 / 10.072 | 4.915 / 9.932 | 5.232 / 10.415 |
| Schema（1,020/轮） | GPT-OSS | 288.382 / 10.538 | 2.212 / 2.149 | 165.033 / 25.614 |
| Schema（1,020/轮） | Kimi K3 | 228.499 / 8.926 | 1.844 / 1.845 | 119.794 / 21.267 |
| Schema（1,020/轮） | DeepSeek V4 Pro | 187.439 / 8.358 | 1.529 / 1.894 | 117.561 / 21.208 |

## 成功、拒绝、错误与配对数量

计数均池化 3 轮。`ok/rejected/error` 不等价于标准兼容性结论，只表示本 benchmark 固定输入与固定路径上的实际状态。

| Workload | Tokenizer | XGrammar ok/rejected/error | llguidance ok/rejected/error | Paired |
|---|---|---:|---:|---:|
| Structural large | 三套均相同 | 9 / 0 / 0 | 9 / 0 / 0 | 9 |
| Structural small | 三套均相同 | 99 / 0 / 0 | 99 / 0 / 0 | 99 |
| JSON large | 三套均相同 | 6 / 15 / 0 | 12 / 3 / 6 | 6 |
| JSON small | 三套均相同 | 66 / 9 / 0 | 69 / 3 / 3 | 63 |
| Tool | 三套均相同 | 10,224 / 12 / 0 | 10,218 / 18 / 0 | 10,218 |
| Schema | GPT-OSS | 2,505 / 516 / 39 | 2,466 / 12 / 582 | 2,151 |
| Schema | Kimi K3 | 2,505 / 516 / 39 | 2,463 / 15 / 582 | 2,148 |
| Schema | DeepSeek V4 Pro | 2,505 / 516 / 39 | 2,466 / 12 / 582 | 2,151 |

正式运行产生的 oneOf fallback、allOf ongoing、multipleOf unsupported 等 warnings 没有被过滤，相应的成功、拒绝和错误记录均保留在原始 JSON 中。这个 benchmark 是延迟比较，不是 JSON Schema 标准一致性裁判；paired 条件也不证明两个引擎接受的完整语言或每一步完整位图完全等价。

## Dynamic 首次 Mask 长尾

mean 与 P50 反向的主要原因不是普遍的固定开销，而是少数 case 在 XGrammar dynamic 模式首次触达部分状态时发生非常昂贵的 Mask 物化。`maskgen_us_per_call` 的 mean 因此会被少量调用显著拉高。

小型 JSON Schema 的两个代表例子：

- `Github_hard---o13152.json`：GPT-OSS 下 XGrammar 三轮 E2E 为 3.97–4.10 秒，llguidance 为 20.4–22.0 ms；Kimi K3 下约 3.14–3.15 秒对 19.2 ms；DeepSeek V4 Pro 下约 2.46–2.47 秒对 18.8–19.5 ms。
- `Github_easy---o9774.json`：XGrammar 按 tokenizer 约 1.58–2.52 秒，llguidance 约 6.8–9.5 ms。

完整 schema corpus 中更重的例子包括：

- `maskbench::Github_ultra---o16062.json`：XGrammar 按 tokenizer 约 10.36–15.92 秒，llguidance 约 37.9–58.4 ms。
- `maskbench::Github_ultra---o66714.json`、`maskbench::Github_ultra---o66715.json`：XGrammar 约 8.0–17.1 秒，llguidance 约 29.7–41.0 ms。
- `maskbench::Snowplow---sp_261_Normalized.json`：XGrammar 约 8.9–14.0 秒，llguidance 约 124–146 ms。

这些 case 在三轮和三套 tokenizer 上都重复出现，属于确定性的 workload 热点，而不是单次系统抖动。后续优化应优先剖析这些 schema 的 adaptive token-mask 构造与缓存复用；在问题解决前，不能只引用 P50 隐藏生产环境可能遇到的冷状态长尾。

## Tool sample ID 修复与补跑

主全矩阵确实执行并保存了每套 tokenizer、每个引擎的 10,236 条 tool records（3,412 条输入 × 3 轮），但原脚本用 `round + function name` 作为 `sample_id`。冻结数据中函数名存在重复，每轮只有 1,992 个不同名称，因此生成 paired 字典时同名记录互相覆盖，主 run 的旧 tool paired 数量错误地变成 `1,992 × 3 = 5,958`。

修复后 `sample_id` 加入每轮稳定 ordinal：`r{round}:i{ordinal}:{function_name}`。补跑原始结果的每套 tokenizer、每个引擎均满足：

- records：10,236；
- unique sample IDs：10,236；
- paired records：10,218。

因此本文完全弃用主 run 的旧 tool paired summary，所有 tool 倍率和绝对延迟都来自 `benchmark-20260812T112201Z`。补跑 CPU 与主 run 不同不会影响同 run 内的引擎倍率，但禁止拿 tool 的绝对毫秒数与其他 workload 做跨硬件归因。

## 复现

完整矩阵：

```bash
cd /home/yixind/xgrammar/tmp/2026-08-10-enhance-speed-1/standalone-benchmark
XGRAMMAR_BENCH_WHEEL=/home/yixind/xgrammar/tmp/2026-08-10-enhance-speed-1/builds/final-candidate-v6/dist/xgrammar-0.2.5-cp312-cp312-linux_x86_64.whl \
  modal run benchmark.py \
  --tokenizers gpt-oss,kimi-k3,deepseek-v4-pro \
  --workloads all \
  --rounds 3 --threads 16 \
  --compilation-mode dynamic --cache disabled
```

修复 sample ID 后只补跑 tool workload：

```bash
cd /home/yixind/xgrammar/tmp/2026-08-10-enhance-speed-1/standalone-benchmark
XGRAMMAR_BENCH_WHEEL=/home/yixind/xgrammar/tmp/2026-08-10-enhance-speed-1/builds/final-candidate-v6/dist/xgrammar-0.2.5-cp312-cp312-linux_x86_64.whl \
  modal run benchmark.py \
  --tokenizers gpt-oss,kimi-k3,deepseek-v4-pro \
  --workloads tool-dataset \
  --rounds 3 --threads 16 \
  --compilation-mode dynamic --cache disabled
```

Modal 调度不保证两次请求落到同一 CPU 型号。需要比较新的候选时，应在同一 run、相同配置下同时运行两个引擎，不应与本报告的绝对延迟直接拼表。

## 原始结果与完整性

| 文件 | 内容 | SHA-256 |
|---|---|---|
| `results/formal-full-benchmark-20260812T102753Z.json` | 主全矩阵完整逐 record/Mask 原始结果 | `a55bb94ef1ebc3fed4a89e8b7919531d6169ff0ffa44e6b9b18a90672fc2a276` |
| `results/formal-tool-benchmark-20260812T112201Z.json` | sample ID 修复后的完整 tool 原始结果 | `4663c1076a701af6e05aeff5c2dee3d53ca8af8701410e45ce6fcfa5a5291223` |

原始文件使用 format version 2，结构为 `workload → tokenizer → engines/paired/samples`。紧凑的 `results/modal-benchmark-*.json` 保留运行身份和聚合统计，但不含逐 record samples；本报告的异常分析与完整性审计均以两个 formal 原始文件为准。

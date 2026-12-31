# DGX Spark recipes

Reproducible recipes for serving large models on an **NVIDIA DGX Spark** (GB10,
aarch64, 121.7 GiB unified memory). Each recipe pins a model revision, verifies
every weight shard by SHA-256, asserts its runtime version before a long load,
and exposes an OpenAI-compatible endpoint.

These are working notes that happen to be runnable. Numbers in a recipe README
were measured on the machine described there.

## Recipes

| Recipe | Model | Runtime | Weights | Notes |
|---|---|---|---|---|
| [`Ling-3.0-flash-Fin-GGUF-llamacpp`](recipes/Ling-3.0-flash-Fin-GGUF-llamacpp/) | [inclusionAI/Ling-3.0-flash-Fin](https://huggingface.co/inclusionAI/Ling-3.0-flash-Fin) — `bailingmoe3`, 124B total / 5.1B active | llama.cpp `server-cuda` | GGUF, 57–72 GiB | Hybrid KDA + MLA attention; full 262,144 context at ~46 tok/s; MTP self-speculation, no draft model |
| [`Qwen3.8-Flash-Next-NVFP4-vLLM`](recipes/Qwen3.8-Flash-Next-NVFP4-vLLM/) | [Mia-AiLab/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4) — multimodal, MXFP8 attention + NVFP4 PLE | vLLM `TP=1` | NVFP4, 98.66 GiB | PLE table memory-mapped off the GPU; 262K native / 524K via YaRN; ~1.11M FP8 KV tokens. **AGPL**, see its README |
| [`Qwen3.8-Flash-Next-MLX4-TensorFold`](recipes/Qwen3.8-Flash-Next-MLX4-TensorFold/) — **superseded** by the FP4 Zig recipe below | [Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP](https://huggingface.co/Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP) — the same model, MLX 4-bit g32 + MTP head | TensorFold v0.6.1 + upstream's one patch (video, many images, speed) | MLX 4-bit, 105.46 GiB on disk / ~75 GiB resident | 5 concurrent requests at the full 262,144 window by default (1.31M-token int8 KV pool), image and video input; n-gram tables read from SSD. ~2,450 tok/s prefill at 50k, 64 tok/s single-stream sampled decode, needle recalled at 194,851 tokens; five concurrent ~226k prompts completed with 14.4 GiB left. Sizes itself from free memory, so it runs under a cgroup cap and a watchdog. **Same model as the vLLM recipe; run one or the other** |
| [`Qwen3.8-Flash-Next-FP4-TensorFold-Zig`](recipes/Qwen3.8-Flash-Next-FP4-TensorFold-Zig/) | [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) — the same model, NVIDIA's quantization-aware-distilled FP4 | TensorFold v1.2.7 Zig engine (`tensorfold-native`) + 5 patches, built locally | NVFP4 experts + MXFP8, 95.24 GiB on disk / ~81 GiB resident | 5 concurrent requests at the full 262,144 window (the maximum; no YaRN on v1.2.7), fp8 KV, image input, video and PDF opt-in, structured output, MTP drafts; `ABLIT=1` grafts in a gated abliteration overlay. Measured here: 58 / 154 / 226 tok/s prose decode at 1 / 3 / 5 streams, 197 code at 5, ~2,100 to 2,250 tok/s prefill to 126k; starts in 42 s; tool, image, window-boundary and exactness checks pass. Sizes itself from free memory, so it runs under a cgroup cap and a watchdog. **Same model as the vLLM recipe; run one or the other** |
| [`Nemotron-3.5-Super-VL-NVFP4-vLLM`](recipes/Nemotron-3.5-Super-VL-NVFP4-vLLM/) | [nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4) — Mamba-2/Transformer hybrid MoE, 120B total / 12B active, C-RADIO vision encoder | vLLM `TP=1`, the model card's pinned nightly (`3f1bcfd8`, by digest) | NVFP4, 69.9 GiB + 1.2 GiB dflash draft | The model card's own Spark command: one stream, text + image, dflash with the LiLiCorr draft at 7 tokens, full 1,048,576-token window (2.23M-token FP8 KV pool). 65 GiB used of a 91 GiB budget, so it cannot run beside the Qwen or Clef recipes. ~24–27 tok/s single-stream decode, smoke test passes (reasoning split, thinking off, image). The card's `v0.32.0` tag was not on Docker Hub, hence the nightly. Video, long-context prefill and the no-draft baseline are not measured |
| [`Qwen3.8-27B-pi-LoRA-vLLM`](recipes/Qwen3.8-27B-pi-LoRA-vLLM/) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + [harness-hub/Qwen3.8-27B-pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted) — dense 27B hybrid (48 of 64 layers linear attention), RL-tuned LoRA for the pi coding agent | vLLM `v0.26.0` (by digest), `--enable-lora` | BF16, 51.8 GiB (or NVFP4, 20.4 GiB) + 0.6 GiB LoRA (r=32) | The adapter card's evaluation command: base and adapter served side by side (`qwen3.8-27b`, `qwen3.8-pi`), thinking off, `qwen3_xml` tool calls, 4 sequences. The window is the base's native 262,144 (2.1 full-length conversations fit), not the card's 131,072, so the adapter is untested past 131,072. The card's adapter id `-pi` does not exist; `-pi-adapted` does. About 9 min cold start; 34.4 GiB KV pool (541,613 tokens). BF16 decode is bandwidth-bound: 4.3 tok/s for one adapter stream (LoRA costs ~3%). The `pi-mtp` profile (BF16, lossless MTP) reaches 8.4–10.3 tok/s. The `nvfp4` profile (NVIDIA's NVFP4 base, LoRA unmerged, MTP) reaches 22–26 tok/s per stream and 56–73 tok/s across 4, with 20.4 GiB of weights, but drifts from the BF16 weights the adapter was trained on and is unchecked for task quality. Smoke test passes (thinking off, tool call parsed, adapter shifts logprobs). Cannot run beside the Qwen3.8-Flash-Next, Nemotron or DeepSeek recipes. A pi-shaped agent eval (`scripts/pi_eval/`, 18 synthetic tasks, 180 runs on `nvfp4`) shows the adapter using ~30% fewer tool calls than the base on 17 of 18 tasks (p < 0.001) and solving 85/90 vs 81/90. The `base` profile and the card's benchmarks are not measured |
| [`Inkling-2-Mini-NVFP4-vLLM`](recipes/Inkling-2-Mini-NVFP4-vLLM/) | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) — looped MoE, 26.4B total / 3.4B active, text + image, DSpark drafter in the checkpoint | vLLM `TP=1`, `vllm/vllm-openai:inkling-2-mini` (by digest) | NVFP4 + MXFP8 experts, 18.8 GiB | Port of [tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark) (Tech2wild, MIT), three tiers: `standard` (262K, BF16 KV, 1.35M-token pool, ~20 GiB left), `max` (1M, 80 GiB BF16 KV) and `max-fp8` (1M, 74 GiB FP8 KV, 3.31M-token pool, ~9 GiB left). Measured here: ready in 4 to 6 min, ~40 tok/s single-stream decode on long output (DSpark), 125 tok/s aggregate at 8 streams, tool call parsed, 200K needle passes on `max-fp8` (TTFT 130 s). `max`, images and the 1M needle not run here. Cannot run beside the Qwen or Nemotron recipes |
| [`Qwen4-35B-A3B-NVFP4-vLLM`](recipes/Qwen4-35B-A3B-NVFP4-vLLM/) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), a ModelOpt quant of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Hybrid MoE: 35B total / 3B active, 30 of 40 layers Gated DeltaNet, 20B n-gram table, MTP head, text + image + video | vLLM `TP=1`, `vllm/vllm-openai:qwen4` (by digest) | NVFP4 experts + FP8 n-gram table, 43.7 GiB | Won a bake-off here against SGLang (TokenSpeed has no GB10 build): decode is a tie, but vLLM prefills 1.6x faster at 128K and boots 4x faster. Configuration: gmu 0.62 (0.75 froze a Spark), fp8 KV, MTP with 1 draft token, n-gram table read from disk. Two profiles: `standard` (262K, 8 seqs) and `max` (native 1M, 4 seqs); both have a ~3.6–4.0M-token pool. Measured here: **48 / 136 / 207 tok/s decode at 1 / 4 / 8 streams**, ~4,900 tok/s prefill to 128K, ready in 50 s warm. Tool call, image, and needles at 200K and 1M pass (1M TTFT 5.4 min). 41 GiB left, but untested beside other recipes. Quality is not measured against BF16 |
| [`Qwen4-35B-A3B-Aldrise`](recipes/Qwen4-35B-A3B-Aldrise/) | The same checkpoint as the vLLM recipe above, plus 34.3 GiB of ALDRISE sidecars (re-quantized experts, 4-bit n-gram table, four draft models) | **native** [ALDRISE](https://github.com/Aldrise/aldrise-qwen4-spark) V8.3.2 engine, built locally; the `vision` profile runs it in Docker | NVFP4 + QTIP experts, 43.7 + 34.3 GiB on disk | Two profiles on one port: `native` (C++ server, host processes) and `vision` (Python server, containers), both text + images. Measured here against vLLM with one script: **122–124 tok/s prose and 163–167 code at 1 stream (vLLM 47 and 52)**, 348–388 at 8 streams, ~17,000 tok/s prefill to 128K (vLLM ~4,200); on V8.3.1 the 1M needle passed with a 68 s TTFT and 42 GiB left. Young, single-model engine with harder expert compression; real accuracy is not measured. Binds to localhost. **Same model as the vLLM recipe; run one or the other** |
| [`DeepSeek-V4.1-Flash-1214-TensorFold`](recipes/DeepSeek-V4.1-Flash-1214-TensorFold/) | [Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark) by default (`DERISKED=0`: [the stock one](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark)), EXL3 mul1 quants of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), plus that checkpoint's Engram shards | TensorFold Zig engine + Mia's 102 patches, built locally, `TP=1` | EXL3 1.55 bpw, 108.6 GiB + 189 GiB Engram shards (packed once into `~/.cache/dsv41-tensorfold`) | Port of [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark). Profiles `text` and `vision` (512K, 4 slots, DSpark drafts) and `full` (1M, needs spark-attic and sudo host setup, not run here). Measured here: **38.6 tok/s single-stream decode, 58 / 81 aggregate at 2 / 4 streams**, ~2,000 tok/s prefill to 128K, 128K needle found, upstream smoke checks pass. First start 22 min (one-time Engram packing), then ~4 min loads. **Leaves only ~5 GiB free**, so nothing else can run. Image input is unreliable. Binds to localhost |
| [`DeepSeek-V4.1-Flash-EXL3-ExLlamaV3`](recipes/DeepSeek-V4.1-Flash-EXL3-ExLlamaV3/) | [vcruz305/DSV4.1-Flash-SAGE-EXL3-1.59bpw](https://huggingface.co/vcruz305/DSV4.1-Flash-SAGE-EXL3-1.59bpw) — 552B backbone + ~196B Engram, 384 routed experts | **native ExLlamaV3** + TabbyAPI, `TP=1` | EXL3 1.59 bpw, 307.72 GiB on disk / 111.16 GiB resident | **No Docker.** GPU must be in ATS addressing mode; weights aliased from `mmap` rather than copied; 189 GiB of Engram read from disk. Needs a 64-byte re-lay before it will fit. **Serving path unqualified** and **AGPL-3.0-only** — see its README |
| [`Ternary-Bonsai-2-27B-GGUF-llamacpp-prism`](recipes/Ternary-Bonsai-2-27B-GGUF-llamacpp-prism/) | [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) — `qwen35`, 27.36B, ternary g128 at a true 1.72 bpw | **native PrismML llama.cpp fork**, built for `sm_121` | PQ2_0, 7.21 GB on disk / 6.70 GiB resident | **No Docker, and stock llama.cpp produces fluent nonsense on these files.** Hybrid attention (48 of 64 blocks linear) costs only 64 KiB/token of KV, so four concurrent 262,144-token slots fit in 77.9 GiB. 1040 t/s prefill, 29.8 t/s decode. Vision via mmproj; XML tool calls. Needle recalled at 254,032 tokens, though an open upstream bug (#27756) says it should not have been. The PTQ1_0 pack decodes 16% faster here, contradicting the model card — see its README |
| [`Karpo-Decision-31B-NVFP4-torch`](recipes/Karpo-Decision-31B-NVFP4-torch/) | [MachinePulseAI/karpo-decision-31B-NVFP4](https://huggingface.co/MachinePulseAI/karpo-decision-31B-NVFP4) — 31B multimodal decision model (Gemma 4 31B fine-tune): probabilities per option, no text generation | **native** upstream PyTorch server in a uv venv, System One API | NVFP4, 19.1 GiB | **Built to run beside the Qwen4 ALDRISE recipe.** Capped at 32k tokens and 28 GiB of GPU memory; costs 32 GiB, leaves about 19 GiB (16k is a smaller option). Measured here: 145 ms at ~300 tokens, 6.1 s at 13k, 20 s at 30k, 6.6 req/s; each server runs at about half speed while the other is busy. Accuracy not measured here. Binds to localhost |
| [`NemoChonk-Nano-95B-MXFP4-spark-cu`](recipes/NemoChonk-Nano-95B-MXFP4-spark-cu/) | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano): 95.2B total / 6.7B active, text + image | **native** [spark.cu](https://github.com/andginja/spark.cu) v12.0.2, built locally | MXFP4 as released + two draft models, 60.2 GiB | 64 tok/s prose, 77 code (sampled), 9,800 tok/s prefill at 128K. Profile `karpo` (default: low-memory weights, 262K context, 512K-token pool) runs beside the Karpo recipe at 16K with 17.1 GiB free at worst; `solo` (upstream's 1M settings) has not been run. Binds to localhost on `:8020` |
| [`Clef-Flash-FP8-transformers`](recipes/Clef-Flash-FP8-transformers/) — **superseded** by the Karpo recipe above | [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) — 9B multimodal decision model: Qwen3.5-9B + a joint schema head, probabilities per option, no text generation | **native transformers** in a uv venv, SystemOne API | BF16 checkpoint, served as FP8 decoder linears, 18.7 GiB resident | **Built to run beside the Qwen TensorFold recipe on `int8x1`, not instead of it.** FP8 converted at load (85/86 decisions match BF16); 100 ms at ~330 tokens, 9.3 req/s. Its watchdog is tuned to fire before TensorFold's, so a memory squeeze costs Clef, not Qwen. `vllm serve` would drop the decision head — see its README |

## Quick start

```bash
git clone https://github.com/amarjeet/dgx-spark-recipes.git
cd dgx-spark-recipes/recipes/Ling-3.0-flash-Fin-GGUF-llamacpp

./download.sh iq4xs     # 64 GiB, checksum-verified, resumable
./preflight.sh iq4xs    # asserts build number, memory, shards, disk, port
./start.sh iq4xs        # serves on :8008
./scripts/smoke.py
./status.sh
./stop.sh
```

Or from the repo root, which runs preflight then start:

```bash
./scripts/run-ling-3.0-flash-fin-gguf.sh iq4xs
```

Every recipe has the same shape, so the second one reads the same as the first:

```bash
cd dgx-spark-recipes/recipes/Qwen3.8-Flash-Next-NVFP4-vLLM

./download.sh           # 98.66 GiB, pinned revision, checksum-verified
./preflight.sh          # image contents, memory budget, GPU tenancy, port
./start.sh              # serves on :8888
./scripts/smoke.py
```

The other two are native, not Docker, and each has a step before it will
serve. DeepSeek needs a re-lay:

```bash
cd dgx-spark-recipes/recipes/DeepSeek-V4.1-Flash-EXL3-ExLlamaV3

./download.sh           # 307.72 GiB, pinned revision, checksum-verified
./relay.sh              # 64-byte re-lay, ~118 GiB rewritten
./preflight.sh          # ATS mode, toolchain, symlink chain, memory budget, port
./start.sh              # serves on :8009 via TabbyAPI
```

Ternary Bonsai needs a build, because its runtime has no aarch64 binary to pull:

```bash
cd dgx-spark-recipes/recipes/Ternary-Bonsai-2-27B-GGUF-llamacpp-prism

./build.sh              # pinned llama.cpp fork, compiled for sm_121 (~20 min, once)
./download.sh pq2       # 7.8 GB, pinned revision, checksum-verified
./preflight.sh wide     # fork binary, sm_121, Hadamard metadata, budget, port
./start.sh wide         # serves on :8010
./scripts/smoke.py      # includes a needle test at depth -- read that recipe's README
```

Nemotron is Docker like the vLLM recipe above, serves on `:8013`, and has a
`nodraft` profile that skips the draft model:

```bash
cd dgx-spark-recipes/recipes/Nemotron-3.5-Super-VL-NVFP4-vLLM

./download.sh           # 69.9 GiB model + 1.2 GiB draft, pinned, checksum-verified
./preflight.sh          # image flags, checkpoints, 97 GiB free-memory check, port
./start.sh              # serves on :8013 (spark profile; ~12 min cold)
./scripts/smoke.py      # reasoning split, thinking off, an image
```

The pi LoRA recipe is the same shape on `:8014`. One server answers for both
the base and the adapter:

```bash
cd dgx-spark-recipes/recipes/Qwen3.8-27B-pi-LoRA-vLLM

./download.sh           # 51.8 GiB BF16 base + 0.6 GiB LoRA, pinned, checksum-verified
./preflight.sh          # image contents, adapter shape, 97 GiB free-memory check, port
./start.sh              # serves qwen3.8-27b and qwen3.8-pi on :8014
./scripts/smoke.py      # thinking off, tool call parsed, adapter changes output
```

**One GPU, one pool.** These recipes cannot run at the same time — each default
profile wants 60–111 GiB of a 121.7 GiB unified pool. Preflight refuses to start
a second and names what is holding the memory.

There are three designed exceptions. Karpo Decision (`:8019`) runs next to Qwen4
ALDRISE, or at 16K next to NemoChonk Nano on spark.cu (`:8020`); start Karpo second. The older one is Clef-Flash next to Qwen3.8-Flash-Next on
TensorFold's one-stream profile. Start Qwen first:

```bash
cd dgx-spark-recipes/recipes/Qwen3.8-Flash-Next-MLX4-TensorFold
./start.sh restart int8x1    # 1 x 262,144 tokens, text only; leaves ~33.0 GiB

cd ../Clef-Flash-FP8-transformers
./setup.sh                   # uv project -> ~/venvs/clef-flash (once)
./download.sh                # 17.77 GiB, pinned revision, checksum-verified
./start.sh                   # serves on :8012; preflight checks load peak and steady state
./scripts/smoke.py
```

Memory is partitioned between them; compute is not, so each runs at roughly
half speed while the other is busy. Clef's README has the measurements.

Note that the DeepSeek and Ternary Bonsai recipes are **native**, so unlike the
Docker recipes nothing caps them from outside: there is no cgroup limit and no
watchdog between a bad budget and a hung kernel. (Clef-Flash is native too, but
adds both: a systemd user scope with a memory cap, and its own watchdog.) Each one's `profiles.sh`
derives the budget per profile and `preflight.sh` refuses a profile that cannot
fit, but that check is the only guard.

## Requirements

- NVIDIA DGX Spark (GB10, `aarch64`). Recipes assert the architecture and refuse
  to run elsewhere — the measurements and memory budgets assume this machine.
- Docker with the NVIDIA container runtime (`--gpus all`).
- `curl`, `python3` (stdlib only — no pip installs), `nvidia-smi`.
- [`uv`](https://docs.astral.sh/uv/), for the recipes with Python
  dependencies (Karpo Decision, Clef-Flash). It installs into its own venv under `~/venvs/`,
  never into the system Python.
- A Hugging Face token for gated repos. Export `HF_TOKEN`, or log in with
  `hf auth login`; recipes read the standard token file. The Hub works
  anonymously at a lower rate limit.

## Storage: the DGX Spark layout

Every recipe here follows one storage convention, called the **DGX Spark
layout**. In one sentence: *heavyweight reusable data lives exactly once, at
each tool's own standard default location, and never inside a recipe
directory.*

So a recipe directory holds code, config and manifests — a few hundred
kilobytes. Model weights land in `~/.cache/llama.cpp`, the Hugging Face cache
stays at `~/.cache/huggingface`, and both are shared with every other recipe on
the host rather than downloaded per recipe. For Docker recipes the host cache is
bind-mounted onto *the same path the tool defaults to inside the container*, so
nothing needs a cache environment variable at all.

Every path is an environment-overridable variable whose default is that standard
location: the override makes a recipe portable, the default makes it correct
with no setup. [CONVENTIONS.md](CONVENTIONS.md) has the full rules, the complete
environment variable reference, and the reasoning about sharing one GPU between
servers.

The convention is also packaged as an agent skill, so a coding agent working in
this repo applies it without being told:

**[`amarjeet/agent-skills` → `dgx-spark-layout`](https://github.com/amarjeet/agent-skills/tree/main/skills/dgx-spark-layout)**
— storage rules for serving recipes.
**[`amarjeet/agent-skills` → `dgx-spark-training-layout`](https://github.com/amarjeet/agent-skills/tree/main/skills/dgx-spark-training-layout)**
— the companion for fine-tuning runs.

Install either by copying it into `.agents/skills/`, `.claude/skills/` or
`.cursor/skills/`.

## Repository layout

```
dgx-spark-recipes/
├── CONVENTIONS.md      storage rules, recipe shape, reproducibility
├── recipes/            one self-contained directory per model+runtime
└── scripts/            thin launchers (preflight + start); set no paths
```

## Security note

Recipes bind `0.0.0.0` (except `Qwen4-35B-A3B-Aldrise`, `DeepSeek-V4.1-Flash-1214-TensorFold`, `Karpo-Decision-31B-NVFP4-torch` and `NemoChonk-Nano-95B-MXFP4-spark-cu`, which bind loopback)
and publish their port on all interfaces, with **no API
key and CORS open** — llama.cpp warns about this at startup. That is fine behind
a trusted network and not fine anywhere else. Set `HOST=127.0.0.1` to keep a
server on loopback.

## License

[MIT](LICENSE) for this repository, **except** where a recipe says otherwise.

Two recipes are licensed differently and cannot be otherwise. Both are ports of
AGPL work, so AGPL §5(c) requires the derived works to stay AGPL. Each ships its
own `LICENSE` and documents the reasoning in its README.

| Recipe | Licence | Copyright |
|---|---|---|
| [`Qwen3.8-Flash-Next-NVFP4-vLLM`](recipes/Qwen3.8-Flash-Next-NVFP4-vLLM/) | **AGPL-3.0-or-later** | © 2026 [MiaAI Lab](https://x.com/MiaAI_lab) (original), © 2026 amarjeet (port) |
| [`DeepSeek-V4.1-Flash-EXL3-ExLlamaV3`](recipes/DeepSeek-V4.1-Flash-EXL3-ExLlamaV3/) | **AGPL-3.0-only** | © 2026 Victor Cruz (original), © 2026 amarjeet (port) |

**The two tags differ, and the difference is load-bearing.** MiaAI Lab chose
`-or-later`; Victor Cruz chose `-only`. Marking the DeepSeek port `-or-later`
would grant permission under a future licence version that upstream never gave,
so each carries its own upstream's tag exactly. One consequence: code may move
from the `-or-later` recipe into the `-only` one — "or later" permits use under
v3 — but **not** the other way.

- [`Qwen3.8-Flash-Next-NVFP4-vLLM`](recipes/Qwen3.8-Flash-Next-NVFP4-vLLM/) is a
  port of [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark)
  and carries upstream's code verbatim under `files/`.
- [`DeepSeek-V4.1-Flash-EXL3-ExLlamaV3`](recipes/DeepSeek-V4.1-Flash-EXL3-ExLlamaV3/) is a
  port of [vcruz305/DeepSeek-V4.1-Flash-EXL3-DGX-Spark-recipe](https://github.com/vcruz305/DeepSeek-V4.1-Flash-EXL3-DGX-Spark-recipe)
  (`one-spark-tp1`). It also serves through TabbyAPI, which is independently
  AGPL-3.0 and installed by you rather than vendored here.

[`Qwen3.8-Flash-Next-MLX4-TensorFold`](recipes/Qwen3.8-Flash-Next-MLX4-TensorFold/) is also a MiaAI Lab port,
but of their TensorFold repository, which is MIT. It is MIT here too, carries no code
from the AGPL vLLM recipe, and ships upstream's notice and TensorFold's in its own `LICENSE`.
TensorFold itself is Apache-2.0 from 0.6.0, so the recipe also ships that license for its patch.

[`Inkling-2-Mini-NVFP4-vLLM`](recipes/Inkling-2-Mini-NVFP4-vLLM/) is a port of
[tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark),
which is MIT, © 2026 Tech2wild. It is MIT here too and ships upstream's notice in its own `LICENSE`.

MIT code may be incorporated into those recipes; their AGPL code may **not** be
copied back into the MIT parts of this repository. Per AGPL §5, holding all of
them in one repository is an aggregate and does not make the other recipes AGPL.

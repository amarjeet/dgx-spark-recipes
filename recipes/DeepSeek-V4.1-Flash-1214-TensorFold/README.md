# DeepSeek-V4.1-Flash-1214 · EXL3 1.55 bpw · TensorFold · one Spark

[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one DGX Spark, as packaged by Mia's AI Lab in
[MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark):
Mia's 1.55 bpw EXL3 quantization (by default the DERISKED one, [Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark); see below),
[TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine with Mia's 102 patches, DSpark speculative decoding, native CUDA vision,
and an OpenAI and Anthropic compatible API.

This recipe does not copy Mia's scripts. It runs them from a pinned checkout and supplies pinned weights, this repo's storage layout,
three profiles and extra checks.

**Status: runs on this host** in the `text` and `vision` profiles, measured 2026-12-18. The `full` profile needs host setup that needs sudo (below) and has not been run here. Image input is unreliable (see below).

## Run

```bash
./download.sh                  # 297.7 GiB into the HF cache, sha256-verified, resumable (DERISKED=0: the stock weights)
./build.sh                     # pinned upstream checkout into ~/src, engine image (~26 min)
./start.sh                     # text profile; first start also packs Engram and builds kernels
./start.sh restart vision      # switch profile
./status.sh
./bench.sh                     # upstream's smoke checks and bench, results in OUT_DIR
./stop.sh
./download.sh --prune-engram   # after the first start: drop the raw Engram shards (189 GiB)
```

From the repo root, `scripts/run-deepseek-v4.1-flash-1214.sh [restart] [PROFILE]` does the same as `start.sh`.
It listens on `127.0.0.1:8018` as `deepseek-v4.1-flash`, whichever variant is loaded (`./status.sh` says which). `HOST=0.0.0.0` opens it to the network; there is no API key unless `API_KEY=1`.

| Profile | Context | Images | Needs |
|---|---|---|---|
| `text` (default) | 524,288 | off | nothing else on the GPU, 110 GiB MemAvailable |
| `vision` | 524,288 | native CUDA encoder | the same |
| `full` | 1,048,576 | native CUDA encoder | also [spark-attic](https://github.com/bertholomus/spark-attic) (upstream's measured setup) |

All three serve 4 streams from one shared KV pool. Any of upstream's knobs can be set in the environment
(`DRAFTS=0`, `PARALLEL=2`, `CONTEXT=...`; see `scripts/config.sh` in the checkout).

## DERISKED (the default) or stock weights

Upstream's `DERISKED` flag picks between Mia's two 1.55 bpw checkpoints. This recipe defaults to `DERISKED=1`
(upstream defaults to 0); `DERISKED=0 ./download.sh` and `DERISKED=0 ./start.sh ...` use the stock one.

| `DERISKED` | Checkpoint | Quantized from |
|---|---|---|
| `1` (default) | [Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark) | [Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) |
| `0` | [Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) |

Blackfrost describes its model as a direct edit of DeepSeek's weights (no fine-tuning data) aimed at
cybersecurity work; expect its refusal and safety behaviour to differ from DeepSeek's. Mia measures the two quantizations
as about equal against their sources (PPL drift +0.70% vs +0.72%, top-1 agreement 93.38% vs 93.43%). Both are 108.6 GiB
with the same DSpark and vision parts, and both read the same Engram shards (Mia's `external_engram.sha256` lists the
same hashes), so the packed tables are shared. Each variant has its own weights view and, because upstream keys its caches by
that view's name, its own ~108 GiB fast-load copy and kernel cache: the first start of a variant takes ~13 min more.
The measurements below are of the stock weights.

## Why the context is halved without spark-attic

The weights take 107.6 GiB of a 121.7 GiB box. Upstream fits 1M context only by borrowing 2 GiB of GB10 display carveout through
spark-attic, and reports 3.8 GiB as the lowest MemAvailable it then saw. This host has no spark-attic, so the `text` and `vision`
profiles use 512K, which upstream gives as its fallback.

## Measured here

DGX Spark (GB10, 121.7 GiB, driver 580.178.04, kernel 7.0.0-1025-nvidia), 2026-12-18, no spark-attic, desktop not running but
not disabled, Claude Code and a terminal multiplexer also running (~0.65 GiB). One run each.

| | `text` | `vision` | Mia's numbers (`full`, with spark-attic) |
|---|---|---|---|
| Decode, 1 stream (256 tokens, thinking off) | 38.6 tok/s (36.2-40.1) | not run | 34.0 (thinking on, temp 1) |
| Decode, 2 / 4 streams, aggregate | 58.1 / 81.3 tok/s | not run | 49.0 / 59.8 (thinking on, temp 1) |
| Prefill 8K / 32K / 128K | 1,970 / 2,086 / 1,964 tok/s | not run | 2,145 / 2,118 / 1,932 |
| Time to first token, 128K prompt | 62.4 s | not run | 68.2 s |
| Needle at 128K (depth 0.6) | found | not run | |
| Upstream's smoke checks (replies, streaming, stop, tool call round trip, greedy repeat, thinking on/off) | all pass | | |
| MemAvailable after load / lowest seen | 5.8 / 4.85 GiB (during the bench) | 4.8 / 4.95 GiB | 4.4 / 3.8 GiB |

The decode rows are not like for like: upstream measured with thinking on at temperature 1, this with upstream's `bench.py`
defaults (thinking off). Prefill matches upstream's within 8%.

**Load times.** The first start took 22 min: 15.5 min of one-time preparation (packing the Engram tables from 189 GiB of shards,
checking the kernel list), then 6 min 17 s to load, which also writes a 108 GiB fast-load copy. Later loads read that copy:
3 min 56 s. Switching profile re-runs the kernel-list check (~7 min) before loading; a restart in the same profile does not
(3 min 45 s from `./start.sh restart vision` to the smoke test passing).

**Images are unreliable.** The native encoder runs (1.2-8.4 s an image, 84-175 MiB that it frees again), and some descriptions
are right: an aircraft wing over clouds, a low-poly desert illustration. Others are not: a close-up of a cat came back as
"repeated text" in four variants (512 and 1344 px, JPEG and PNG, thinking on and off), with thinking on the model said it saw
no image at all, and a two-colour test card became "blue Chinese lettering". The JPEG decoder is ruled out (the same photo fails
as PNG, a working one works in both). Upstream's own checks were OCR on screenshots and an encoder parity test, not photos.
Not tried: upstream's Python vision sidecar (`VISION_NATIVE=0`).

**Not measured:** the `full` profile (no spark-attic here), contexts past 128K, accuracy benchmarks, long agent sessions.

## Setting up the host for the `full` profile

Each step needs sudo, so none is done by these scripts. `preflight.sh` reports each one.

1. Install [spark-attic](https://github.com/bertholomus/spark-attic) as its INSTALL.md says. It validates driver 580.178.04, which this host runs.
   It lends nothing while a display is in use.
2. `echo 'vm.watermark_boost_factor=0' | sudo tee /etc/sysctl.d/90-watermark-boost.conf && sudo sysctl --system`
3. Boot to text mode: `sudo systemctl set-default multi-user.target`, then reboot.
4. Before a start after a large file copy: `echo 1 | sudo tee /proc/sys/vm/compact_memory`.

`kho=off`, the other kernel setting upstream requires, is already on this host's command line.

## Memory guards

Upstream's: `start.sh` waits up to 2 minutes for 110 GiB MemAvailable (`MIN_AVAIL_GIB`), the engine refuses a KV pool that would
leave under 1.5 GiB (`PoolDoesNotFit`), and `scripts/memguard.sh` kills the container when MemAvailable stays under 1.5 GiB for
4 s or falls under 1 GiB. `preflight.sh` adds: no other GPU container or process, port free, weights complete, disk for what the
first start writes.

## Storage

| What | Where | Size |
|---|---|---|
| Mia's checkpoint(s) | `~/.cache/huggingface/hub/models--Mia-AiLab--DeepSeek-V4.1-Flash-1214-{DERISKED-,}One-DGX-Spark` | 108.6 GiB each |
| DeepSeek's Engram shards 47 and 48 | `~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214` | 189.1 GiB, removable once packed |
| Hard-link views of both | `~/dgx-spark/base-models/DeepSeek-V4.1-Flash-1214-*` | no extra space |
| Upstream checkout | `~/src/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-b08c320` | small |
| Packed Engram, fast-load copy, kernels, logs | `~/.cache/dsv41-tensorfold` (upstream's default) | ~300 GiB, +108 GiB per extra variant |
| Bench results, state | `~/.local/state/dgx-spark-recipes/DeepSeek-V4.1-Flash-1214-TensorFold` | small |

**Why hard links:** upstream mounts the weights folder into its containers. The Hugging Face cache stores files as symlinks into
`blobs/`, which point nowhere inside such a mount. `scripts/link_view.py` makes a folder of hard links to the same files instead.
Deleting the cache entry alone therefore frees nothing; delete the view too.

## What is pinned

| | |
|---|---|
| Upstream recipe | `b08c3201e943` (its first and only commit, 2026-12-17) |
| Engine | TensorFold `83b5b7f18657` + upstream's patches 0001-0102, Zig 0.17.0, `nvcr.io/nvidia/pytorch:26.07-py3` |
| Image tag | `tensorfold-dsv41:dsv41-mul1-tp2-3304323c2bfe` (a hash of everything that goes into it) |
| Checkpoint (`DERISKED=1`) | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark` @ `2f1d3c7b0bf1`, `manifests/model-derisked.json` |
| Checkpoint (`DERISKED=0`) | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` @ `79cfc0c795b7`, `manifests/model.json` |
| Engram | `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349`, `manifests/engram.json` |

Upstream downloads the checkpoint unpinned; here it is pinned. The Engram sha256s match the `external_engram.sha256` in Mia's checkpoint.
At first start, upstream's prepare step also fetches two pinned build-only trees (TensorFold `c4646171` and
[jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)) to generate kernels.

## Credits and licenses

- **Recipe, patches, tools:** Mia's AI Lab, Apache-2.0. Nothing of theirs is copied into this directory.
- **Engine:** TensorFold by Ash Hart and contributors, Apache-2.0. **EXL3 format:** ExLlamaV3 by turboderp, MIT.
- **Model:** DeepSeek, MIT; DERISKED weights by Blackfrost Research, MIT. **Quantization:** Mia's AI Lab, MIT.
- **This recipe's scripts** are MIT, except `scripts/download_snapshot.py` (AGPL-3.0-or-later, copied from `Qwen3.8-Flash-Next-NVFP4-vLLM` via `Qwen4-35B-A3B-Aldrise`).
  `scripts/make_manifest.py` is this repo's, unchanged.

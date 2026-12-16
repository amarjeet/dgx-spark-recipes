# Qwen4-35B-A3B · NVFP4 · vLLM + MTP

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a hybrid MoE released 2026-12-03 (Apache 2.0):
- **Size:** 35B total / 3B active, plus a 20B n-gram (PLE) embedding table and a 1-layer MTP head.
- **Layers:** 40. Thirty are Gated DeltaNet linear attention; every fourth is Qwen Sparse Attention (2 KV heads, with an indexer).
- **MoE:** 256 experts, 8 routed + 1 shared.
- **Input:** text, image and video.
- **Context:** 1,048,576 tokens native.

This recipe serves [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), a ModelOpt quant: routed experts NVFP4 (group 16), the n-gram table FP8, the rest BF16, 43.7 GiB. It is a community checkpoint; Qwen ships only BF16 and FP8.

**Status: runs on this host.** `standard` and `max` both started and passed their checks here on 2026-12-05. Numbers are in [Measurements](#measurements).

## Run

```bash
./download.sh                 # 43.7 GiB into the HF cache, sha256-verified, resumable
docker pull vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
./preflight.sh [profile]      # image, checkpoint, gmu cap, GPU tenancy, memory, port, disk
./start.sh [profile]          # serves on :8016, waits for /health, watches memory
./scripts/sanity.py chat      # two short chats: correctness, TTFT, decode tok/s
./scripts/sanity.py tool      # one tool call through the qwen4 parser
./scripts/sanity.py image     # a generated PNG, name its colour
./scripts/sanity.py needle --tokens 200000
./bench.sh                    # decode at 1,4,8 streams + prefill at 32K/128K, results in OUT_DIR
./status.sh
./stop.sh
```

From the repo root, `scripts/run-qwen4-35b-a3b-nvfp4.sh [profile]` runs preflight and then start.
`DRY_RUN=1 ./start.sh` prints the `docker run` command.

- **Download speed:** set `HF_TOKEN`. Anonymous downloads were throttled to about 10 KiB/s per file here.

| Profile | Window | Sequences | Use |
|---|---|---|---|
| `standard` (default) | 262,144 | 8 | chat, agents, tools |
| `max` | 1,048,576 | 4 | whole repositories and long documents. A 1M prompt takes ~5.4 min to its first token |

Both profiles share the same configuration:
- `--gpu-memory-utilization 0.62`;
- fp8 KV;
- MTP with one draft token;
- the n-gram table read from disk.

The pool holds about 3.6–4.0M tokens either way. Only the 10 sparse-attention layers keep a KV cache, so a token costs little.

## Why vLLM, and why these flags

The model card lists SGLang, vLLM and TokenSpeed.
- **TokenSpeed:** its Qwen4 recipe targets datacenter Blackwell only (`flashinfer_trtllm`). It has no sm_12x or aarch64 build, so it was not tried.
- **vLLM and SGLang:** each was run here on the same NVFP4 weights on 2026-12-04. Neither had a merged Qwen4 release yet, so each ran from its `:qwen4` image. Same prompts, 1,024 tokens each, `reasoning_effort: low`:

| Engine and configuration | Decode tok/s at 1 / 4 / 8 streams | Prefill tok/s at 32K / 128K | Boot | MemAvailable after |
|---|---|---|---|---|
| **vLLM, MTP 1, n-gram table on disk, gmu 0.62** (this recipe) | **47.4 / 141 / 208** | **4,870 / 4,880** | **133 s** (50 s warm) | **41 GiB** |
| vLLM, MTP 1, n-gram table in memory, gmu 0.68 | 38.5 / 141 / 169 | 5,340 / 2,940 | 87 s | 34 GiB |
| SGLang `lmsysorg/sglang:qwen4` (0.5.24.dev1), NEXTN 1 step | 49.3 / 138 / 205 | 4,050 / 2,980 | 586 s | 36 GiB |
| SGLang, NEXTN 3 steps | 38.3 / 119 / 164 | 4,100 / 3,010 | 569 s | 36 GiB |

- **Decode:** a tie.
- **Long prompts:** vLLM prefilled 1.6x faster at 128K.
- **Boot:** vLLM was 4x faster.
- **SGLang's KV cache:** it chooses an FP4 KV cache by default on Blackwell (2.5M tokens, with an accuracy warning), so its runs held more context but were not the same configuration.
- **SGLang's DFlash2 draft model:** not tried. Its card lists no license, and SGLang ran it only from an unmerged branch.

The flags follow [tonyd2wild/Qwen4-35B-A3B-DGX-Spark](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) (MIT):
- **`--kv-cache-dtype fp8`:** the recipe default, NVFP4 KV, fails on sm_12x in this image (`cake_qsa_nvfp4` kernel sources missing).
- **MTP with 1 draft token, not the vLLM recipe's 3:** 3 is slower on GB10. That was measured here too: SGLang at 3 steps fell from 49 to 38 tok/s.
- **`--engram-config '{"disk_offload":true}'`:** the 10M-row n-gram table is read on demand straight out of the checkpoint's safetensors in the HF cache. No copy is written anywhere.
  - Without the flag, the table is kept in memory (~20 GiB) and starves the KV pool at gmu 0.62.
  - Raising gmu to 0.68 to compensate measured slower anyway (row 2).
- **`--gpu-memory-utilization 0.62`:** 0.75 hard-froze a Spark (no OOM kill, a power cycle). `GMU_CAP` (0.68) is enforced by preflight and start.

## What is pinned

| | |
|---|---|
| Model | `b5e5f103d041…` (2026-12-07), 36 files, 43.7 GiB, every one checksummed in `manifests/nvfp4.json` |
| Image | `vllm/vllm-openai:qwen4` by digest `63a160da…` (vLLM `0.1.dev26393+gf247de72b`, Python 3.14), the digest tonyd2wild tested |

- **Pin history:** the recipe launched on `7d83fac3c8f0`. `b5e5f103d041` takes Qwen's 2026-12-07 MTP weights and tokenizer/chat-template fixes; the main-model weights are unchanged. Speed did not change ([comparison](#pin-comparison-max-2026-12-16)).
- **Image check:** `preflight.sh` reads the image's vLLM source for the `qwen4` model and parsers, `index_share_for_mtp_iteration` and `engram_config.disk_offload`. A different image fails there rather than minutes into a load.
- **Model argument:** this vLLM build requires the model as the first positional argument.
- **Remote code:** `--trust-remote-code` is needed because the tokenizer is Python in the checkpoint (`tokenization_qwen4.py`). That file is covered by the manifest's checksums.
- **Regenerating the manifest:** `scripts/make_manifest.py RadixArk/Qwen4-35B-A3B-NVFP4 <rev> manifests/nvfp4.json`.

## Memory

vLLM's budget (gmu x MemTotal, 75.5 GiB at 0.62) comes out of the same 121.7 GiB the OS uses.
- **Before launch:** `preflight.sh` and `start.sh` refuse to launch unless MemAvailable covers it plus 6 GiB.
- **gmu cap:** they also refuse a gmu above `GMU_CAP`.
- **While loading:** `start.sh` kills the container if MemAvailable drops under `KILL_FLOOR_GIB` (4).
- **Measured headroom:** in every run here, MemAvailable stayed at 41–42 GiB once serving, including through a 1M-token prompt.
- **Page cache:** before launching, `start.sh` drops clean page cache when passwordless sudo is available.
- **Restart policy:** `RESTART_POLICY` defaults to `no`.

**It does not fit beside the other large recipes** (Qwen3.8-Flash-Next, Nemotron, Inkling, Qwen3.8-27B). Stop them first. The 41 GiB left over might hold a small co-tenant such as Clef-Flash, but that has not been tried.

## Storage

Nothing heavy is in this directory.
- **Checkpoint:** lives in the shared Hugging Face cache. It is loaded by repo id and `--revision` with `HF_HUB_OFFLINE=1`.
- **n-gram table:** with disk offload it is read from those same files.
- **Compile caches:** the vLLM, flashinfer and triton caches are the shared defaults, mounted onto the container's own default paths. So no cache env var is set inside, and a second start reuses the JIT (50 s instead of 133 s).
- **Logs, state and results:** logs, the active profile, verification stamps and bench results go to `OUT_DIR` (`~/.local/state/dgx-spark-recipes/Qwen4-35B-A3B-NVFP4-vLLM/`).

## Using it

OpenAI-compatible at `http://<host>:8016/v1`; model `qwen4-35b-a3b`.
- **Thinking:** comes back in `reasoning_content` and shares `max_tokens`.
- **Effort:** goes in `chat_template_kwargs.reasoning_effort`: `xhigh`, `high` (the template default), `low`, or `none` (`off` on the model card).
- **Tool calls:** use the `qwen4` parser with auto tool choice.
- **Images:** go in as OpenAI `image_url` parts. Video is untested here.
- **Sampling (model card):**
  - thinking: temperature 1.0, top_p 0.95, top_k 20;
  - non-thinking: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5.
- **Client timeouts:** set 10+ minutes for near-1M prompts.

```bash
curl -s http://localhost:8016/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
  "max_tokens": 1024,
  "chat_template_kwargs": {"reasoning_effort": "low"}
}'
```

## Knobs

All optional:
- `PORT` (8016).
- `HOST` (`0.0.0.0`). There is no API key; `127.0.0.1` keeps it off the LAN.
- `IMAGE`, `CONTAINER_NAME` (`qwen4-35b-a3b`), `SERVED_MODEL_NAME`.
- `MAX_MODEL_LEN` and `MAX_NUM_SEQS` (per profile).
- `GPU_MEMORY_UTILIZATION` (0.62) and `GMU_CAP` (0.68).
- `MTP_TOKENS` (1; 0 disables).
- `ENGRAM_DISK_OFFLOAD` (1; 0 keeps the n-gram table in memory).
- `MEM_HEADROOM_BYTES`, `KILL_FLOOR_GIB`, `RESTART_POLICY`.
- `EFFORT` (for `bench.sh`, default `low`).
- The storage variables in [CONVENTIONS.md](../../CONVENTIONS.md).

## Measurements

DGX Spark (GB10, 121.7 GiB), image digest `63a160da`, checkpoint `7d83fac3c8f0` (the previous pin), 2026-12-05, nothing else running, JIT caches warm from the bake-off.

| | `standard` | `max` |
|---|---|---|
| Ready after | 50 s (133 s on the first, cold start) | 60 s |
| KV pool | 3,592,480 tokens, 13.7x at 262,144 | 3,953,580 tokens, 3.77x at 1,048,576 |
| MemAvailable once serving | 41–42 GiB | 41–42 GiB |
| `sanity.py chat` | pass both ("391", planets), 55–57 tok/s on short answers | |
| `sanity.py tool` | `get_weather({"city":"Atlanta"})` parsed | |
| `sanity.py image` | pass ("Red") | |
| Needle at 50% depth | 200,020 tokens: pass, TTFT 45.4 s (4,405 tok/s), decode 51.6 tok/s | 999,918 tokens: pass, TTFT 321 s (3,115 tok/s), decode 45.0 tok/s |

### Throughput (`./bench.sh`, `standard`)

Method:
- Natural-language and code prompts, each held to exactly 1,024 tokens, `reasoning_effort: low`, after a warm-up request.
- Per-stream decode is completion tokens over the time after the first token.
- Acceptance length is the MTP mean from vLLM's `/metrics`.
- Prefill is one fresh prompt with thinking off, timed to the first token.

| Concurrency | Per stream tok/s (min / mean / max) | Aggregate tok/s | TTFT | MTP acceptance |
|---|---|---|---|---|
| 1 | 48.1 | 47.9 | 0.08 s | 1.68 |
| 4 | 34.3 / 35.9 / 39.3 | 136.4 | 0.16 s | 1.72 |
| 8 | 26.0 / 27.3 / 29.0 | 207.0 | 0.18 s | 1.72 |

| Prompt | TTFT | Prefill tok/s |
|---|---|---|
| 31,914 tokens | 6.5 s | 4,910 |
| 127,778 tokens | 26.3 s | 4,855 |

These match tonyd2wild's NVFP4 figures (48.1 / 140.9 tok/s at 1 / 4 streams).

### Pin comparison (`max`, 2026-12-16)

Three `./bench.sh 1,4 1024` runs per pin, mean (range); prefill is one run per pin. No other requests ran during them. The old pin's server had been up 11 days; the new one was freshly started.

| | `7d83fac3c8f0` (old MTP) | `b5e5f103d041` (12/07 MTP) |
|---|---|---|
| 1 stream, decode tok/s | 47.1 (46.1–48.8) | 47.6 (47.2–48.2) |
| 1 stream, MTP acceptance | 1.69 (1.65–1.76) | 1.67 (1.66–1.68) |
| 4 streams, aggregate tok/s | 135.8 (133.3–137.3) | 134.8 (133.4–137.0) |
| 4 streams, MTP acceptance | 1.72 (1.71–1.74) | 1.72 (1.70–1.74) |
| Prefill tok/s at 32K / 128K | 4,947 / 4,785 | 4,976 / 4,869 |

The differences are within run-to-run noise. `sanity.py` `chat`, `tool` and `image` pass on the new pin; the needle test was not repeated. Only one draft token was tested.

Not measured here:
- accuracy against BF16 or FP8. NVFP4 experts plus fp8 KV are both lossy, and this is a community quant;
- video;
- concurrency above 8;
- Qwen's official FP8 checkpoint.

## Credits and licenses

- **Spark flags:** [tonyd2wild/Qwen4-35B-A3B-DGX-Spark](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) by Tech2wild, MIT. It is the source of the GB10 findings this recipe relies on:
  - gmu 0.62, and the 0.75 freeze;
  - the NVFP4 KV failure;
  - MTP 1 beating 3;
  - n-gram disk offload.
- **Script shape:** `scripts/sanity.py` derives from the same author's Inkling 2 Mini `sanity.py` (MIT). The rest of the script shape follows this repo's `Inkling-2-Mini-NVFP4-vLLM`. The MIT notice is in [`LICENSE`](LICENSE).
- **vLLM:** Qwen4 support, the [Qwen4 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) and the `vllm/vllm-openai:qwen4` image. Apache 2.0.
- **Model:** [Qwen](https://huggingface.co/Qwen), Apache 2.0. NVFP4 quantization by [RadixArk](https://huggingface.co/RadixArk), Apache 2.0.
- **This recipe's scripts** are MIT, except `scripts/download_snapshot.py`. That file is copied from `Qwen3.8-Flash-Next-NVFP4-vLLM` with its AGPL-3.0-or-later header, as in the Inkling and Nemotron recipes.

# Qwen4-35B-A3B · ALDRISE engine · native or vision

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on [ALDRISE](https://github.com/Aldrise/aldrise-qwen4-spark) V8.2, a CUDA engine written for this one model on this one GPU.
It uses the same checkpoint as [`Qwen4-35B-A3B-NVFP4-vLLM`](../Qwen4-35B-A3B-NVFP4-vLLM/), plus 34.3 GiB of ALDRISE sidecars: re-quantized experts, a 4-bit n-gram table and four draft models.

**Status: runs on this host.** Both profiles were measured here on 2026-12-17 against the vLLM recipe with the same script.

## Run

```bash
./build.sh                    # pinned commit into ~/src, ~7 min
./download.sh                 # checkpoint (shared with the vLLM recipe) + sidecars, sha256-verified
./start.sh                    # native
./start.sh vision             # or with image input
./start.sh restart vision     # switch: stops the running profile, starts the other (~2 min)
./bench.sh                    # checks, decode, prefill, 12-turn chat, 200K needle
./status.sh
./stop.sh                     # stops whichever profile is running
```

`DRY_RUN=1 ./start.sh vision` prints the two commands. From the repo root, `scripts/run-qwen4-35b-a3b-aldrise.sh [native|vision]` does the same as `start.sh`.

| Profile | HTTP server | Runs as | Input |
|---|---|---|---|
| `native` (default) | C++ (`q4_http`) | two host processes | text; an image gets HTTP 400 |
| `vision` | Python (`server_ipc.py`) | two containers on the vLLM recipe's image | text + images |

Both run the same engine binary and flags, on the same port (8017) and model name (`qwen4-35b-a3b`). Only one runs at a time, and neither fits beside another large model.

## Measurements

DGX Spark (GB10, 121.7 GiB), 2026-12-17, nothing else on the GPU. Engine commit `4879161e1736`, checkpoint `b5e5f103d041`, `osaq295` experts, fp8 KV.
vLLM is the `max` profile of the sibling recipe. One run each. Replies are capped at 1,024 tokens, `reasoning_effort: low`, temperature 1.0.

| | vLLM `max` | `native` | `vision` |
|---|---|---|---|
| Decode, prose, 1 stream (mean of 4 prompts) | 47.3 tok/s | 125.5 | 122.9 |
| Decode, code, 1 stream (mean of 4 prompts) | 51.7 tok/s | 203.3 | 229.0 |
| Decode, 4 streams, aggregate | 133.7 tok/s | 227.4 | 221.8 |
| Decode, 8 streams, aggregate | 129.8 (4 ran, 4 queued) | 311.0 | 333.8 |
| Prefill, 32K | 4,305 tok/s, 7.4 s | 14,196, 2.3 s | 14,301, 2.2 s |
| Prefill, 128K | 4,197 tok/s, 30.6 s | 14,698, 8.7 s | 14,281, 9.0 s |
| Same 128K prompt again (prefix cache) | 0.46 s | 0.01 s | 0.01 s |
| Needle, 200K | pass, 49.1 s | pass, 14.6 s | pass, 14.0 s |
| Needle, ~1M | pass, 321 s (2026-12-05) | pass, 91.6 s | not run |
| 12-turn coding chat, mean decode | 47.9 tok/s | 195.0 | 170.6 |
| Arithmetic and word problems, greedy | 30/30 | 30/30 | 30/30 |
| Tool calls | 35/35 | 5/5 | 34/35 |
| Solid-colour images | 4/4 | refused | 4/4 |
| Ready after | 66 s | 106 s | 129 s |
| MemAvailable, idle / lowest seen | 42 / 41 GiB | 55 / 46 GiB | 52 / 50 GiB |

- **The two profiles decode alike.** Their greedy speeds match within 1%; the sampled differences are sampling luck.
- **Code decodes faster than prose**, because more of the drafts are accepted. Single prompts ranged from 104 to 263 tok/s sampled.
- **8 streams:** vLLM's `max` profile admits 4. Its `standard` profile measured 207 tok/s at 8, on a different prompt set.
- **Upstream's 276 tok/s** for code was not reached as an average here; single prompts came close.
- **The 12-turn chat** showed no lost reasoning, no loops and no Chinese characters on either profile. The conversations differ between servers, so compare its speed, not its length.

**Not measured:** accuracy on real benchmarks or against BF16. The 30 problems are easy and all three servers score full marks, so they show the engine is not broken, not that its harder expert compression is free. Agent sessions longer than 12 turns, real photos, and `osaq10`, `mip1` and `bf16` settings were not run either.

## Differences a client will notice

- **`reasoning_effort: "none"` inside `chat_template_kwargs` fails**: HTTP 400 on `native`, HTTP 500 on `vision`. vLLM accepts it. Send `"off"` or `"enable_thinking": false`. A top-level `"reasoning_effort": "none"` works on `native`.
- **`min_tokens` is ignored.**
- **`/v1/models` on `native` claims image support** that it does not have.

## If replies go wrong

Upstream issue [22](https://github.com/Aldrise/aldrise-qwen4-spark/issues/22) reports stray Chinese words and missing reasoning. It did not happen here. The reporter lost the Chinese words, but still saw one reasoning loop, with:

```bash
KV_DTYPE=bf16 DENSE_KEEP_OUT=3 MOE_DECODE_THINKING_ONLY=0 ./start.sh restart native    # slower, more memory; not measured here
```

## Security

`HOST` defaults to `127.0.0.1`, unlike this repo's other recipes. There is no API key and any web origin is allowed.
The `vision` server also opens whatever an image part names: any URL (including services on this host) and any file inside its container. Do not set `HOST=0.0.0.0` on a network you do not trust.

## What is pinned

| | |
|---|---|
| Engine | `4879161e1736` (V8.2; upstream has no release tag for it), built in `~/src/aldrise-qwen4-spark-4879161` |
| Checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `b5e5f103d041`, `manifests/nvfp4.json` |
| Sidecars | `ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121` @ `c3ec3195aad0`, `manifests/sidecars.json` |
| Image (`vision`) | `vllm/vllm-openai@sha256:63a160da…` |

Upstream pins checkpoint `7d83fac3c8f0`. Only shards 10 and 11 and some tokenizer and template files differ, and the 12/07 change was to the MTP head, which this engine does not use.

## Storage and memory

- **Sidecars** are in `~/.cache/aldrise/v8/quant_cal`, the engine's own default (`QUANT_CAL`). They are real files because its asset check refuses hub-cache symlinks.
- **Checkpoint** stays in the shared Hugging Face cache. **Source and build** are in `SRC_ROOT`. **Logs, results and the state file** are in `OUT_DIR`.
- **`/dev/shm/aldrise-qwen4.*`** holds the socket and settings of a running server; `stop.sh` removes it.
- **Memory guard:** a start needs 90 GiB of MemAvailable (`NEED_GIB`). `scripts/memwatch.sh` kills the server if MemAvailable stays under 5 GiB (`KILL_FLOOR_GIB`) for three seconds. The kill was tested here by raising the floor.

## Knobs

`HOST`, `PORT`, `SERVED_MODEL_NAME`, `MAX_CTX` (1048576), `MAX_BATCH` (8), `MOE_VARIANT` (`osaq295`, `osaq10`, `mip1`; run `download.sh` with it first), `KV_DTYPE`, `MOE_DECODE_TOPK`, `MOE_DECODE_THINKING_ONLY`, `DENSE_KEEP_OUT`. Any `Q4_*` variable overrides upstream's `unified_decode.env`.

## Credits and licenses

- **Engine and sidecars:** ALDRISE, Apache-2.0. The engine command lines in `start.sh` come from its two launchers. No upstream source is copied into this directory.
- **Model:** Qwen, Apache-2.0; NVFP4 quantization by RadixArk.
- **This recipe's scripts** are MIT, except `scripts/download_snapshot.py` (AGPL-3.0-or-later, copied from `Qwen3.8-Flash-Next-NVFP4-vLLM`).

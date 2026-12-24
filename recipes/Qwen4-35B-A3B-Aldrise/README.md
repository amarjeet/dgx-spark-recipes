# Qwen4-35B-A3B · ALDRISE engine · native or vision

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on [ALDRISE](https://github.com/Aldrise/aldrise-qwen4-spark) V8.3.1, a CUDA engine written for this one model on this one GPU.
It uses the same checkpoint as [`Qwen4-35B-A3B-NVFP4-vLLM`](../Qwen4-35B-A3B-NVFP4-vLLM/), plus 34.3 GiB of ALDRISE sidecars: re-quantized experts, a 4-bit n-gram table and four draft models.

**Status: runs on this host.** Both profiles were measured here on 2026-12-24, and the vLLM recipe on 2026-12-17, with the same speed tests.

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
| `native` (default) | C++ (`q4_http`) | two host processes | text + images (video upstream, not tested here) |
| `vision` | Python (`server_ipc.py`) | two containers on the vLLM recipe's image | text + images |

Both run the same engine binary and flags, on the same port (8017) and model name (`qwen4-35b-a3b`). Only one runs at a time, and neither fits beside another large model.

## Measurements

DGX Spark (GB10, 121.7 GiB), nothing else on the GPU. Engine commit `4fb6cde15ec3`, checkpoint `b5e5f103d041`, `osaq295` experts, fp8 KV, 2026-12-24.
V8.2 is this recipe's previous pin (`vision` profile), measured the same day. vLLM is the `max` profile of the sibling recipe, 2026-12-17.
One run each. Replies are capped at 1,024 tokens, `reasoning_effort: low`; sampled means temperature 1.0.

| | vLLM `max` | V8.2 | `native` | `vision` |
|---|---|---|---|---|
| Decode, prose, 1 stream, sampled (mean of 4 prompts) | 47.3 tok/s | 121.2 | 118.4 | 127.7 |
| Decode, code, 1 stream, sampled | 51.7 tok/s | 206.6 | 176.4 | 179.7 |
| Decode, prose, 1 stream, greedy | 48.6 tok/s | 132.4 | 145.7 | 146.3 |
| Decode, code, 1 stream, greedy | – | 195.6 | 205.6 | 206.7 |
| Decode, 4 streams, aggregate | 133.7 tok/s | 216.7 | 251.2 | 258.1 |
| Decode, 8 streams, aggregate | 129.8 (4 ran, 4 queued) | 307.1 | 367.4 | 373.6 |
| Prefill, 32K | 4,305 tok/s, 7.4 s | 14,615, 2.2 s | 16,787, 1.9 s | 17,056, 1.9 s |
| Prefill, 128K | 4,197 tok/s, 30.6 s | 14,674, 8.7 s | 17,459, 7.3 s | 17,456, 7.3 s |
| Same 128K prompt again (prefix cache) | 0.46 s | 0.01 s | 0.01 s | 0.01 s |
| Needle, 200K | pass, 49.1 s | pass, 14.0 s (12-17) | pass, 11.7 s | pass, 11.8 s |
| Needle, ~1M | pass, 321 s (2026-12-05) | pass, 91.6 s (12-17, `native`) | pass, 67.8 s | not run |
| 12-turn coding chat, mean decode | 47.9 tok/s | 170.6 (12-17) | 188.4, 202.9 | 185.2 |
| Arithmetic and word problems, greedy | 30/30 | 30/30 | 30/30 | 30/30 |
| Tool calls, whole / streamed | 35/35 / – | 5/5 / 5/5 | 5/5 / 5/5 | 5/5 / 5/5 |
| Images: one colour / left and right colours | 4/4 / – | 4/4 / 12/12 | 4/4 / 12/12 | 4/4 / 12/12 |
| Ready after | 66 s | 129 s (12-17) | 120 s | 139 s |
| Lowest MemAvailable seen | 41 GiB | 35 GiB | 42 GiB (after the 1M prompt) | 49 GiB |

- **Against V8.2:** prefill is 15 to 19% faster, 8 streams about 20% faster, and greedy decode 5 to 11% faster. Sampled code was slower in these runs (four prompts, which range from 137 to 240 tok/s by sampling luck).
- **The two profiles decode alike.** Their greedy speeds match within 1%.
- **V8.2's 35 GiB** was seen after two days of use and during a build, so it does not compare directly.
- **Long replies are normal here.** In the 12-turn chat 4 to 7 replies hit the 8,192-token cap, and one was all reasoning with no answer. vLLM did the same (5 and 1). No loops and no lost reasoning.
- **vLLM at 8 streams:** `max` admits 4. Its `standard` profile measured 207 tok/s at 8, on a different prompt set.

### Stray Chinese characters

English replies sometimes contain a Chinese word. The same 96 long prompts (high effort, up to 2,048 tokens, `native`) on each version:

| Replies with Chinese characters | V8.2 | V8.3.1 |
|---|---|---|
| 8 at once | 10 of 64 | 1 of 64 |
| One at a time | 2 of 32 | 1 of 32 |

It is rarer in V8.3.1, not gone: one of the two `native` 12-turn chats had 6 characters. vLLM also produced one, in a greedy run.

**Not measured:** accuracy on real benchmarks or against BF16. The 30 problems are easy and every server scores full marks, so they show the engine is not broken, not that its harder expert compression is free. Agent sessions longer than 12 turns, real photos, and `osaq10`, `mip1` and `bf16` settings were not run either.

## Differences a client will notice

- **`reasoning_effort: "none"` inside `chat_template_kwargs` fails on `vision`**: HTTP 500. vLLM accepts it. Send `"off"` or `"enable_thinking": false`; a top-level `"reasoning_effort": "none"` works. `native` gave HTTP 400 on V8.2 and was not retried.
- **`min_tokens` is ignored.**

## If replies go wrong

Upstream issue [22](https://github.com/Aldrise/aldrise-qwen4-spark/issues/22) reports stray Chinese words and missing reasoning. The first happens here (see above), the second did not. The reporter lost the Chinese words, but still saw one reasoning loop, with:

```bash
KV_DTYPE=bf16 DENSE_KEEP_OUT=3 MOE_DECODE_THINKING_ONLY=0 ./start.sh restart native    # slower, more memory; not measured here
```

## Security

`HOST` defaults to `127.0.0.1`, unlike this repo's other recipes. There is no API key and any web origin is allowed.
Both servers open whatever an image part names: any URL (including services on this host) and any file they can read. For `vision` that is what its container mounts; for `native` it is **every file your user can read**. Do not set `HOST=0.0.0.0` on a network you do not trust, and prefer `vision` when you do.

## What is pinned

| | |
|---|---|
| Engine | `4fb6cde15ec3` (tag `v8.3.1`), built in `~/src/aldrise-qwen4-spark-4fb6cde` |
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

`HOST`, `PORT`, `SERVED_MODEL_NAME`, `MAX_CTX` (1048576), `MAX_BATCH` (8), `MOE_VARIANT` (`osaq295`, `osaq10`, `mip1`; run `download.sh` with it first), `KV_DTYPE`, `MOE_DECODE_TOPK`, `MOE_DECODE_THINKING_ONLY`, `DENSE_KEEP_OUT`, `HOT32K` (1), `BATCH_ECAP` (36), `BATCH_ECAP_OUTER` (4). Any `Q4_*` variable overrides upstream's `unified_decode.env`.

## Credits and licenses

- **Engine and sidecars:** ALDRISE, Apache-2.0. The engine command lines in `start.sh` come from its two launchers. No upstream source is copied into this directory.
- **Model:** Qwen, Apache-2.0; NVFP4 quantization by RadixArk.
- **This recipe's scripts** are MIT, except `scripts/download_snapshot.py` (AGPL-3.0-or-later, copied from `Qwen3.8-Flash-Next-NVFP4-vLLM`).

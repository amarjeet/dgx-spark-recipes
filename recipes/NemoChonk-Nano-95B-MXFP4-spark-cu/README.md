# NemoChonk Nano 95B on spark.cu, with room for Karpo

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (NemoChonk Nano: 95.2B total, 6.7B active, text and images) on [spark.cu](https://github.com/andginja/spark.cu) v12.0.2, a CUDA engine written for this model on this GPU. Native, no Docker.

**Status:** the `karpo` profile was run here on 2026-12-31, alone and beside Karpo. `solo` has not been run; its memory figure is an estimate.

## Run

```bash
./build.sh          # pinned commit into ~/src, one compile at a time, capped at 20 GiB
./download.sh       # 60.2 GiB into the Hugging Face cache, sha256-verified, resumable
./start.sh          # karpo profile, on 127.0.0.1:8020; runs preflight first
./bench.sh          # checks, decode, prefill, 12-turn chat
./status.sh
./stop.sh
```

| | `karpo` (default) | `solo` |
|---|---|---|
| Meant for | running beside [Karpo Decision](../Karpo-Decision-31B-NVFP4-torch/) at 16K | running alone |
| Low-memory weights (`BITPLANE_INPLACE`) | 1 | 0 |
| Longest context (`MAX_SEQ`) | 262,144 | 1,048,576 |
| Shared KV pool (`KV_TOKENS`) | 524,288 | 2,097,152 |
| Requests at once (`MAX_BATCH`) | 4 | 8 |
| Memory wanted at start (`NEED_GIB`) | 76 GiB (69 used at start, about 72 after heavy use) | 104 GiB (estimate) |

In `karpo`, two full-length chats fill the pool, and saved prefixes share it. spark.cu warns about this at startup.
Neither profile fits beside the Qwen4 ALDRISE server or any other large model.

## Measured here

One DGX Spark, 2026-12-31, `karpo` profile, `v12-lossless`, `NO_GLOBAL_SAM=1`, nothing else running. Ready in 75 s.

| | Result |
|---|---|
| Reading a prompt, 32K / 128K / 200K | 9,876 / 9,764 / 8,975 tok/s |
| Writing, sampled, prose / code | 64 / 77 tok/s |
| Writing, greedy, prose / code | 84 / 104 tok/s |
| 4 requests, total | 173 tok/s |
| 8 requests, total (4 wait their turn) | 166 tok/s |
| Sums and logic | 30/30 |
| Tool calls, whole / streamed | 5/5, 5/5 |
| Image colours / left-right halves | 4/4, 11/12 |
| A fact inside 200K tokens | found |
| 12-turn coding chat, up to 50K tokens (Karpo up but idle) | 93 tok/s; no loops or empty replies; 1 of 12 hit the test's 8,192-token limit |
| Start of a follow-up reply in that chat | under 0.1 s |

Low-memory mode reads prompts 6 to 11% slower than upstream reports for full memory.

## Original pages

| What | Page | Pinned here |
|---|---|---|
| Engine | [andginja/spark.cu](https://github.com/andginja/spark.cu), [release v12.0.2](https://github.com/andginja/spark.cu/releases/tag/v12.0.2) | `2dbbf638ad2c` |
| Model | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `001e8a39c5a0`, `manifests/model.json` |
| Draft model, DFlash2 | [andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12](https://huggingface.co/andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12) | `4afc550a34ad`, `manifests/dflash.json` |
| Draft model, EAGLE-3 | [andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap) | `e325da650245`, one file of the repo, `manifests/eagle3.json` |
| Benchmark | [SparkModelBench leaderboard](https://enntity.github.io/sparkmodelbench/) | read 2026-12-31 |

`start.sh` calls upstream's `scripts/launch.sh` and only sets its variables. What differs from upstream's defaults:

| | Upstream | Here |
|---|---|---|
| Preset | `v12-crown` | `v12-lossless` |
| Capacity | 1M context, 2M pool, 8 requests | the `karpo` profile above; `solo` matches upstream |
| Address | `0.0.0.0:8080` | `127.0.0.1:8020` |
| Weights | `./models` in the checkout | Hugging Face cache |
| Source | as tagged | four fixes, in `patches/` |

**Fix 1, stream JSON:** v12.0.2 leaves out a closing brace in the last event of every streamed chat reply, so strict JSON clients fail on it. `build.sh` applies the one-character patch and `preflight.sh` checks for it. v12.1.0 and later have this fix.

**Fix 2, reuse of long conversations:** upstream never saves a conversation that needs more than a quarter of the KV pool, and logs nothing. Every turn then reads the whole conversation again. With a 1M pool the limit was 262,144 tokens, and turns at 350K took about 40 s to start. The patch makes the share a setting, `SNAPSHOT_POOL_PCT`, set to 50 here. Upstream's main branch still had the fixed quarter on 2027-01-01.

**Fix 3, request size:** upstream refuses any request over 32 MiB with HTTP 413 and logs nothing. Clients resend every image as base64 on each turn, so a long chat with screenshots gets there far below the context limit. pi then reports a context overflow, compacts, and can fail again. The limit is now `MAX_BODY_MIB`, 128 here, and each refusal is logged. A proxy in front may have its own limit.

**Fix 4, memory of image requests:** upstream's [#82](https://github.com/andginja/spark.cu/pull/82), merged after v12.1.1. Before it, a long request with images could take up to 13.5 GiB and keep it until a restart.

| Image requests, 1M pool, without Karpo | Right | First turn / next turn |
|---|---|---|
| 40 MiB, 11 images behind 100K tokens of text | 3/3 | 18.6 s / 0.3 s |
| 101 MiB, 26 images behind 250K tokens, with a 350K chat running | 3/3 | 54 s / 0.8 s |

Free memory fell by 5.7 GiB in the second test, which includes the pool filling up. Test: `./bench.sh images 40 100000`.

### Upstream's numbers

From the v12.0 README, one DGX Spark, **full-memory mode and 8 requests**. For this host see above.

| | `v12-lossless` | `v12-crown` |
|---|---:|---:|
| Decode, code / prose / structured | 104 / 81 / 200 tok/s | 112 / 103 / 254 tok/s |
| 4 / 8 requests, aggregate | 215 / 319 tok/s | 243 / 355 tok/s |
| Prefill, 32K / 128K | 11,065 / 10,434 tok/s | 11,171 / 10,549 tok/s |
| Agent tasks, long-context lookups | 12/12, 24/24 | 12/12, 24/24 |
| GSM8K-100 | 98 | 98 |

`v12-crown` consults fewer of the model's experts while writing; `v12-lossless` does not. Despite the name, `v12-lossless` is not bit-exact: its prompt loss is 0.012 above the reference, the same as `v12-crown`.

Mistral's card gives this model 35.6 on the Artificial Analysis Intelligence Index v5.0.2 at **Max** effort (Qwen4-35B-A3B: 24.7). Clients get High unless they send `"reasoning_effort": "max"`. Mistral recommends `temperature` 1.0 and `min_p` 0.005.

## Beside Karpo

```bash
./start.sh                                                    # first
cd ../Karpo-Decision-31B-NVFP4-torch
MAX_LENGTH=16384 GPU_CAP_GIB=26 ./start.sh                    # second
```

Start Karpo straight after this server. Its preflight wants 48 GiB: 49.5 GiB is free after a fresh start, but only 46.6 GiB was after eight minutes of benchmarks, and it refused. If that happens, restart this server first, or set `NO_VISION=1` or a smaller `KV_TOKENS`.

| Measured, Karpo at 16K | |
|---|---|
| Free with both up | 20.4 GiB |
| Lowest free: four 120K prompts here with long requests to Karpo, then the 12-turn chat | 17.1 GiB |
| Writing speed, Karpo idle / busy | 66-83 / 30-38 tok/s |
| Karpo, ~400 tokens, this server idle / busy | 168 / 378 ms |

No errors in either server, and all four 120K lookups were right. Each runs at about half speed while the other is busy.
If memory runs out, Karpo's watchdog stops Karpo under 9 GiB; this one stops spark.cu under 5 GiB (`KILL_FLOOR_GIB`).

### Longer contexts beside Karpo

The defaults stop at 256K. Both of these ran beside Karpo at 16K:

| | 512K | 1M |
|---|---|---|
| This server | `MAX_SEQ=524288` | `MAX_SEQ=1048576 KV_TOKENS=1048576` |
| Karpo's `GPU_CAP_GIB` | 26 | 24 (it peaked at 21.8) |
| Prompt tested, fact found | 500,651 tokens | 995,567 tokens |
| Time to first token | 73 s | 257 s, Karpo busy for part of it |
| Writing at that length | 45 tok/s | 30 tok/s |
| Free memory afterwards | 17.9 GiB | 15.0 GiB; 13.3 GiB at the lowest in later real use |

The pool takes memory as it fills, not at start.

**Reuse between turns stops at `SNAPSHOT_POOL_PCT` of the pool**: 524,288 tokens with the 1M pool, 262,144 with the default one. `start.sh` prints the limit. Above it, every turn reads the whole conversation again. Measured at 350K tokens with the 1M pool, without Karpo: 47.7 s for the first turn, 0.12 s for the next three, all four answers right (`./bench.sh reuse 350000`).

**Many small requests also clear the cache.** The engine keeps the 32 most recently used saves, whatever their size. After 42 small requests, a 352K conversation was gone from the pool.

**Keep all active conversations inside the pool.** With 7 to 9 agent sessions of 100K to 200K tokens on the 1M pool, it was over 90% full, no request reused its earlier text, and replies took over two minutes to start. With fewer sessions, 230K-token turns started in 0.4 to 2.6 s. A proxy's limit on parallel requests does not fix this: it limits requests, not conversations.

## Know before using

- **JSON schemas are not enforced**: `response_format` only adds a hint to the prompt ([#44](https://github.com/andginja/spark.cu/issues/44)).
- **Reasoning can appear in the reply** after tool results, or with thinking off or cut short ([#74](https://github.com/andginja/spark.cu/issues/74)).
- **Thinking is capped** by effort: 1,536 tokens at low, 8,192 at high, 32,768 at max, and at most 75% of `max_tokens`. A request can send `thinking_budget`. `NO_THINK_GUARD=1` removes the caps, but also the protection against endless loops.
- **Drafts reuse other requests' text** (`NO_GLOBAL_SAM=1` stops it). Repeated prompts then look faster than they are, so turn it off to benchmark.
- **No API key, and CORS is open.** Hence `127.0.0.1`. Images are accepted only as base64 data, never fetched from a URL.

## Knobs

`PRESET`, `HOST`, `PORT`, `SERVED_MODEL_NAME` (`nemochonk-nano-95b`), `MAX_SEQ`, `KV_TOKENS`, `MAX_BATCH`, `BITPLANE_INPLACE`, `NEED_GIB`, `NO_VISION`, `NO_THINK_GUARD`, `NO_GLOBAL_SAM`, `SNAPSHOT_POOL_PCT` (50), `MAX_BODY_MIB` (128), `CGROUP_MEM_GIB` (24, host side only), `KILL_FLOOR_GIB`, `EXTRA_FLAGS` (passed to the engine). `DRY_RUN=1 ./start.sh` prints the result.

Logs, results and verification stamps are in `~/.local/state/dgx-spark-recipes/NemoChonk-Nano-95B-MXFP4-spark-cu/`.

## Licences

- **Engine:** spark.cu, MIT. `patches/0004` is upstream's own change; otherwise only the few lines around each patch are copied here.
- **Model and EAGLE-3 draft:** Mistral 5 Ecosystem Open-Weight License. A separate licence from Mistral is needed to offer the model as a service, or above 1 billion US dollars of yearly revenue. **DFlash2 draft:** Apache-2.0.
- **This recipe:** MIT, including patches 0001 to 0003.

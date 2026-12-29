# Karpo Decision 31B (NVFP4) on upstream's PyTorch server, beside ALDRISE

Serves [MachinePulseAI/karpo-decision-31B-NVFP4](https://huggingface.co/MachinePulseAI/karpo-decision-31B-NVFP4), a
**decision model**, natively on one GB10 behind the System One API on port 8019. It is built to run **next to** the
[Qwen4 ALDRISE](../Qwen4-35B-A3B-Aldrise/) server, and to be the one that stops if memory runs short.

| | |
|---|---|
| Model | Gemma 4 31B fine-tune with a linear readout. Text, JSON and images in; a probability for every option of every question out, in one forward pass. **It generates no text.** |
| Checkpoint | `f476d5b56e8d`, 24 files, 19.1 GiB, checksummed in `manifests/nvfp4.json` |
| Runtime | [karpo-decision](https://github.com/machinepulse-ai/karpo-decision) @ `d196613e`, torch 2.14.1 (cu130), a uv project with its venv at `~/venvs/karpo-decision` |
| API | `POST /v1/systemone`, `GET /healthz`. No `/v1/models`, no chat endpoint, **no API key** (binds to localhost) |
| Footprint | 32.2 GiB of `MemAvailable` measured (25 GiB reserved by torch); 18.8 GiB was the lowest left beside ALDRISE |
| Latency | 145 ms at ~300 tokens, 1.3 s at 3.7k, 6.1 s at 13k, 20 s at 30k; 6.6 short requests/s |
| Licence | Model and engine: Apache-2.0. This recipe: MIT |

## Quick start

```bash
./setup.sh            # uv sync --locked into ~/venvs/karpo-decision, then proves the FP4 GEMM is available
./download.sh         # 19.1 GiB into the HF cache, pinned revision, checksum-verified, resumable
./start.sh            # runs preflight; ready in about a minute
./scripts/smoke.py    # known answers, an image, a bad request, concurrent clients
./scripts/limits.py   # oversized, split and image-heavy requests; the server must survive
./bench.sh
./status.sh
./stop.sh
```

**Start ALDRISE first.** Its preflight wants 90 GiB available, which it may not find with Karpo already up.

```bash
curl -s localhost:8019/v1/systemone -d '{
  "state": "Our checkout started returning errors and orders are blocked.",
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle the message?",
                   "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"}},
    "urgency":    {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
    "outage":     {"type": "noul", "instructions": "Is a service down?"}
  }
}'
```

Images go in `"images": ["data:image/png;base64,..."]`. URLs are refused: upstream's `--allow-remote-images` is not
passed.

## Limits

- `MAX_LENGTH` (32,768) is the longest sequence. A longer request is split between its questions, but the state and
  **all the questions' instructions are repeated in every part**; only the options are divided. What still does not fit
  is refused with a 422, never truncated.
- Requests run one at a time, so concurrency adds waiting, not throughput: p50 is 152 ms with 1 client and 1.2 s with 8.
- An image costs up to about 560 tokens and is slow here: 20 images (10.9k tokens) took 18 s.

### 32k (default) and 16k

| | 32k, default | `MAX_LENGTH=16384 GPU_CAP_GIB=26` |
|---|---:|---:|
| Cost in `MemAvailable` | 32.2 GiB | 29 GiB |
| Preflight needs | 50 GiB | 48 GiB |
| Lowest left beside ALDRISE | 18.8 GiB | 20 GiB |
| Full-length pass | 27 s | 13 s |
| Ready in | 66 s | ~40 s |

ALDRISE leaves about 51.6 GiB, so the default only just passes preflight; if it is refused, use 16k. At 32k a fact
placed at 3%, 50% and 97% of a 30k-token log was picked correctly each time (one try per depth, 20 s each). 32,768 is
the longest upstream documents by default and publishes scores for.

## Memory and co-tenancy

There is no KV cache: the footprint is the weights plus one forward pass, and it stops growing once a full-length pass
has run. Four guards, outermost last:

1. **Tokens per pass.** Upstream packs a split request up to 32,768 tokens per pass whatever `--max-length` is, and has
   no flag for it. `server/serve.py` sets it to `MAX_LENGTH`.
2. **A hard cap on torch** (`GPU_CAP_GIB`, 28). Tested at 16k with the cap lowered to 21: a start that needs more exits, and
   a request that needs more gets a 500 while the next one is answered normally.
3. **Admission.** Preflight requires cap + 8 GiB host side + 14 GiB left over.
4. **A watchdog** that kills this server under 9 GiB `MemAvailable`, against 5 GiB for ALDRISE's. It was never needed.

`server/serve.py` also runs a full-length pass before the port opens, and replaces `torchrun`, which one GPU does not
need.

## Measured here

GB10, 2026-12-29, ALDRISE loaded but idle, `MAX_LENGTH=16384`, `TRITON_ATTENTION=1` (default) against 0:

| Input tokens | p50, default | p50, `TRITON_ATTENTION=0` |
|---:|---:|---:|
| 298 | 145 ms | 144 ms |
| 485 | 174 ms | 174 ms |
| 1,131 | 466 ms | 465 ms |
| 3,681 | 1,316 ms | 1,438 ms |
| 13,031 | 6,074 ms | 7,738 ms |

**Both servers busy at once, each runs at about half speed** (Karpo in a tight loop on ~1k-token states; ALDRISE one
stream, 3 essays):

| | Alone | Together |
|---|---:|---:|
| Karpo p50, short request | 146 ms | 312 ms |
| ALDRISE, end to end | 113–123 tok/s | 52–54 tok/s |

**Not measured here:** accuracy, FP8, contexts past 32k, long soaks. Upstream reports 74.66 on the Decision Index
public suite for this build, against 75.05 for BF16 and 75.12 for FP8 (its own runs).

## Repeatability

NVFP4 answers depend on which kernel configuration `torch.compile` picks by timing; upstream saw about 4% of requests
answered differently between two identical machines. Its default cache is in `/tmp`, so a reboot could change answers.
This recipe keeps it in `~/.cache/karpo-decision/torchinductor` (`TORCHINDUCTOR_CACHE_DIR`). Deleting that directory
can change close calls.

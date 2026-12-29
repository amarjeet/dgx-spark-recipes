#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
"""Upstream's karpo_decision.serve.server, made safe to run beside another server on one pool.

Upstream's server is used as is; this file only changes how it is started:

  * tokens per pass  A request longer than --max-length is split into sequences, and those are packed
                     up to Decider.token_budget tokens per forward pass. The budget has no flag and
                     defaults to 32,768 whatever --max-length is, so capping the length alone does
                     not cap the memory. Here the budget is the length.
  * a hard GPU cap   torch may not allocate past GPU_CAP_GIB. A request that would answers 500
                     ("inference failed") and the server goes on; the pool is never touched.
  * a full warm-up   One pass of about MAX_LENGTH tokens and one image before the port opens, so the
                     allocator's high-water mark is reached under the watchdog, not by a later request.
  * no torchrun      One rank needs no launcher or rendezvous port: the process group gets an
                     in-process store, and the pid start.sh records is the server's own.

Usage: serve.py <upstream server arguments>      (GPU_CAP_GIB; --max-length is read from the arguments)
"""
import functools
import os
import time

import torch
import torch.distributed as dist

GIB = 1024**3
os.environ["LOCAL_RANK"] = "0"
dist.init_process_group = functools.partial(dist.init_process_group, store=dist.HashStore(), rank=0, world_size=1)

from karpo_decision.serve import server  # noqa: E402  (after the process group is patched)

FILLER = "The checkout service returned intermittent 502 errors for EU customers after the deploy. "
QUESTION = {"outage": {"type": "noul", "instructions": "Is a service down?"}}


def memory() -> dict[str, float]:
    return {"allocated_gib": round(torch.cuda.memory_allocated() / GIB, 2),
            "reserved_gib": round(torch.cuda.memory_reserved() / GIB, 2),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2)}


def long_request(decider, target: int) -> tuple[dict, int]:
    """A one-question request of just under ``target`` tokens."""

    def build(repeats: int) -> tuple[dict, int]:
        request = {"state": FILLER * repeats, "questions": QUESTION}
        return request, sum(part.length for part in decider.plan(request))

    (_, short), (_, longer) = build(10), build(110)
    per_repeat = (longer - short) / 100
    return build(max(1, int((target - short) / per_repeat) + 10 - 2))


def load_decider(*args, **kwargs):
    decider, warmup = upstream_load(*args, **kwargs)
    decider.token_budget = decider.max_length
    server.log(event="weights", token_budget=decider.token_budget, **memory())
    request, tokens = long_request(decider, decider.max_length)
    for _ in range(2):  # the first pass compiles kernels; the second is the steady state
        started = time.perf_counter()
        decider.decide(request)
        server.log(event="warmup", tokens=tokens, seconds=round(time.perf_counter() - started, 2), **memory())
    decider.decide(server.screenshot_request())
    server.log(event="warmup", image=True, **memory())
    return decider, warmup


upstream_load = server.load_decider
server.load_decider = load_decider

if __name__ == "__main__":
    cap = float(os.environ["GPU_CAP_GIB"])
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * GIB / total), 0)
    server.log(event="cap", gpu_cap_gib=cap, device_total_gib=round(total / GIB, 1))
    server.main()

#!/usr/bin/env python3
"""Prefill throughput of a running Qwen4-35B-A3B server (stdlib only).

Sends one prompt of about N tokens with max_tokens 1 and thinking off, and
reports the time to the answer. The prompt starts with a timestamp so the
prefix cache cannot serve it. Prints one JSON line.

Usage: scripts/bench_prefill.py N        e.g. 128000
Env:   BASE (default http://127.0.0.1:$PORT), PORT (8016), MODEL (qwen4-35b-a3b)
"""
import json, os, random, sys, time, urllib.request

BASE = os.environ.get("BASE", f"http://127.0.0.1:{os.environ.get('PORT', '8016')}")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b")
N = int(sys.argv[1])
WORDS = ("the quick brown fox jumps over a lazy dog while seven wizards quietly juggle "
         "bright purple boxes near ancient rivers").split()
rng = random.Random()
text = " ".join(rng.choice(WORDS) for _ in range(int(N * 0.95)))
body = {"model": MODEL, "max_tokens": 1, "chat_template_kwargs": {"reasoning_effort": "none"},
        "messages": [{"role": "user", "content": f"{time.time()} {text}\nReply with OK."}]}
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    usage = json.load(r)["usage"]
dt = time.time() - t0
p = usage["prompt_tokens"]
print(json.dumps({"prefill_prompt_tokens": p, "ttft_s": round(dt, 2), "prefill_tok_s": round(p / dt)}), flush=True)

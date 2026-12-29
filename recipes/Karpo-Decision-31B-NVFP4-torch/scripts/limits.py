#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
"""Requests at and past the limits: each must answer or be refused, and the server must survive.

  1. one question that cannot fit MAX_LENGTH       422, refused before it reaches the GPU
  2. eight questions with long options, split       200, every answer present
  3. twenty images in one request                  200 or 500 (GPU cap), never a dead server
  4. a small request afterwards                    200, the right answer

Prints the lowest MemAvailable seen, which is what the server next door has to live with.

Usage: scripts/limits.py      (PORT, SMOKE_HOST, MAX_LENGTH)
"""
import base64
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

URL = f"http://{os.environ.get('SMOKE_HOST', '127.0.0.1')}:{os.environ.get('PORT', '8019')}/v1/systemone"
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "16384"))
SENTENCE = "The checkout service returned intermittent 502 errors for EU customers after the deploy. "
OUTAGE = {"type": "noul", "instructions": "Is a service down?"}
low, failures, done = [1e9], 0, threading.Event()


def watch() -> None:
    while not done.is_set():
        with open("/proc/meminfo") as f:
            low[0] = min(low[0], next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 2**20)
        time.sleep(0.2)


def post(body: dict) -> tuple[int, dict, float]:
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode()), timeout=300) as r:
            return r.status, json.load(r), time.perf_counter() - start
    except urllib.error.HTTPError as e:
        return e.code, json.load(e), time.perf_counter() - start


def check(name: str, ok: bool, status: int, seconds: float, detail: str) -> None:
    global failures
    failures += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}: HTTP {status} in {seconds:.1f} s, {detail}")


def noise_png(seed: int, side: int = 768) -> str:
    raw = b"".join(b"\0" + bytes(((x * seed) ^ y) & 255 for x in range(side) for _ in range(3)) for y in range(side))
    chunk = lambda k, p: struct.pack(">I", len(p)) + k + p + struct.pack(">I", zlib.crc32(k + p))  # noqa: E731
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


threading.Thread(target=watch, daemon=True).start()
s, r, t = post({"state": SENTENCE * (MAX_LENGTH // 12), "questions": {"q": OUTAGE}})
check("too long", s == 422, s, t, str(r)[:110])
# Instructions and state are repeated in every part of a split request; only options are divided between parts.
questions = {f"q{i}": {"type": "choice", "instructions": f"Case {i}: which team?",
                       "criteria": {"technical": SENTENCE * (MAX_LENGTH // 60), "sales": "Pricing or new contracts"}}
             for i in range(8)}
s, r, t = post({"state": SENTENCE * 100, "questions": questions})
check("split", s == 200 and len(r["answers"]) == 8, s, t, str(r.get("usage", r))[:110])
s, r, t = post({"state": "Look at the images.", "images": [noise_png(i + 1) for i in range(20)],
                "questions": {"q": {"type": "noul", "instructions": "Is any image a photo of a cat?"}}})
check("20 images", s in (200, 500), s, t, str(r.get("usage", r))[:110])
s, r, t = post({"state": SENTENCE, "questions": {"q": OUTAGE}})
check("still serving", s == 200 and r["answers"]["q"]["noul"] > 0.5, s, t, f"p(true) = {r['answers']['q']['noul']:.3f}")
done.set()
print(f"  lowest MemAvailable {low[0]:.1f} GiB\n{'PASS' if not failures else 'FAILED'}")
sys.exit(1 if failures else 0)

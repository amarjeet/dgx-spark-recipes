#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Speed and soundness of a running NemoChonk Nano server (stdlib only).

Same tests as the Qwen4 ALDRISE recipe, with this model's sampling, so the two compare.
Output is never forced past its natural end: text
generated after end-of-turn is repetitive, which flatters speculative decoding.
Sampling is explicit (temperature 1.0, top_p 0.95, min_p 0.005) unless a test says greedy.

  bench.py decode      each prompt alone (prose and code apart), then 4 and 8 at once
  bench.py prefill     fresh prompts of 32K and 128K tokens, then each again (prefix cache)
  bench.py needle N    a fact at mid-depth of an N-token prompt
  bench.py reuse N     a 4-turn chat that opens with N tokens: later turns must start fast and stay right
  bench.py images M N  requests of M MiB of images behind N tokens of text, then one that forks from them
  bench.py turns       a 12-turn coding chat: reasoning kept, loops, stray Chinese
  bench.py checks      arithmetic, logic, tool calls (whole and streamed) and (if supported) images

Env: BASE (http://127.0.0.1:$PORT), PORT (8020), MODEL (nemochonk-nano-95b), OUT (jsonl, appended)
"""
import base64, json, os, random, re, struct, sys, threading, time, urllib.error, urllib.request, zlib

BASE = os.environ.get("BASE", f"http://127.0.0.1:{os.environ.get('PORT', '8020')}")
MODEL = os.environ.get("MODEL", "nemochonk-nano-95b")
OUT = os.environ.get("OUT")
SAMPLED = {"temperature": 1.0, "top_p": 0.95, "min_p": 0.005}
PROSE = [
    "Write a detailed explanation of how a hash map works, including collision handling, resizing and complexity. No code.",
    "Explain the causes and consequences of the 1929 stock market crash in several paragraphs.",
    "Describe, step by step, how to plan a two-week trip through Japan on a moderate budget.",
    "Write a long short story about a lighthouse keeper who discovers a message in a bottle.",
]
CODE = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and a thorough unittest suite.",
    "Write a Go HTTP server with graceful shutdown, structured logging and a health endpoint, with comments.",
    "Write a C++17 thread-safe bounded queue with blocking and timed operations, plus a multi-threaded test program.",
    "Write a React TypeScript component for a sortable, filterable, paginated table, with all types and example usage.",
]
CJK = re.compile("[" + chr(0x3400) + "-" + chr(0x9FFF) + "]")   # Chinese characters


def emit(**row):
    line = json.dumps(row, ensure_ascii=False)
    print(line, flush=True)
    if OUT:
        with open(OUT, "a") as f:
            f.write(line + "\n")


def call(path, body, timeout=3600):
    return urllib.request.urlopen(urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=timeout)


def chat(messages, effort="low", max_tokens=1024, sampling=SAMPLED, **extra):
    t0 = time.time()
    first = usage = finish = None
    content, reasoning = [], []
    with call("/v1/chat/completions", {
            "model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"reasoning_effort": effort},
            **sampling, **extra}) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                c, k = d.get("content") or "", d.get("reasoning_content") or d.get("reasoning") or ""
                if (c or k) and first is None:
                    first = time.time()
                content.append(c); reasoning.append(k)
                finish = ch.get("finish_reason") or finish
    end = time.time()
    first = first or end
    n = usage["completion_tokens"]
    return {"t0": t0, "end": end, "ttft": first - t0, "tokens": n, "prompt": usage["prompt_tokens"],
            "tok_s": n / max(end - first, 1e-6), "content": "".join(content), "reasoning": "".join(reasoning), "finish": finish}


def user(text):
    return [{"role": "user", "content": text}]


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 1)


def cjk_count(rs):
    return sum(len(CJK.findall(r["content"] + r["reasoning"])) for r in rs)


def decode():
    chat(user("Say hello."), max_tokens=64)
    for label, sampling in (("sampled", SAMPLED), ("greedy", {"temperature": 0})):
        for kind, prompts in (("prose", PROSE), ("code", CODE)):
            rs = [chat(user(p), sampling=sampling) for p in prompts]
            emit(test="decode", streams=1, kind=kind, sampling=label, tok_s=mean(r["tok_s"] for r in rs),
                 each=[round(r["tok_s"], 1) for r in rs], tokens=[r["tokens"] for r in rs],
                 ttft_s=round(sum(r["ttft"] for r in rs) / len(rs), 3), cjk=cjk_count(rs))
    mixed = [p for pair in zip(PROSE, CODE) for p in pair]
    for conc in (4, 8):
        rs, errors = [], []
        def one(p):
            try:
                rs.append(chat(user(p)))
            except Exception as exc:
                errors.append(repr(exc))
        threads = [threading.Thread(target=one, args=(mixed[i],)) for i in range(conc)]
        for t in threads: t.start()
        for t in threads: t.join()
        if errors:
            emit(test="decode", streams=conc, errors=errors)
            continue
        span = max(r["end"] for r in rs) - min(r["t0"] for r in rs)
        emit(test="decode", streams=conc, kind="mixed", sampling="sampled", aggregate_tok_s=round(sum(r["tokens"] for r in rs) / span, 1),
             per_stream=mean(r["tok_s"] for r in rs), tokens=[r["tokens"] for r in rs], ttft_s=round(sum(r["ttft"] for r in rs) / conc, 2))


WORDS = ("harbor lantern ledger orchard copper meadow signal river canvas engine garden window station market granite "
         "thunder velvet compass archive mirror timber falcon beacon quarry summit valley cobalt ember willow glacier").split()


def haystack(tokens, needle=""):
    rng = random.Random(time.time_ns())
    def sentence():
        a, b, c = rng.sample(WORDS, 3)
        return f"The {a} keeper counted {rng.randint(2, 990)} {b} crates past the {c} before noon."
    sample = " ".join(sentence() for _ in range(400))
    with call("/tokenize", {"model": MODEL, "prompt": sample}) as r:
        per = json.load(r)["count"] / 400
    lines = [sentence() for _ in range(int(tokens / per))]
    if needle:
        lines.insert(len(lines) // 2, needle)
    return " ".join(lines)


def prefill():
    for n in (32000, 128000):
        msgs = user(haystack(n) + "\n\nReply with OK.")
        for label in ("cold", "repeat"):
            r = chat(msgs, effort="off", max_tokens=8)
            emit(test="prefill", prompt=r["prompt"], run=label, ttft_s=round(r["ttft"], 2), tok_s=round(r["prompt"] / r["ttft"]))


def needle(n):
    text = haystack(n, "Important note: the access phrase for the north vault is VIOLET-HARBOR-7392.")
    r = chat(user(text + "\n\nWhat is the access phrase for the north vault? Reply with the phrase only."), max_tokens=1024)
    emit(test="needle", prompt=r["prompt"], ok="VIOLET-HARBOR-7392" in r["content"].upper(), ttft_s=round(r["ttft"], 1),
         prefill_tok_s=round(r["prompt"] / r["ttft"]), decode_tok_s=round(r["tok_s"], 1), answer=r["content"][:80])


def reuse(n):
    """Each turn asks for a different fact. A conversation over the engine's snapshot limit is re-read every turn."""
    codes = {place: f"{random.choice(WORDS).upper()}-{random.randint(1000, 9999)}" for place in ("north", "east", "south", "west")}
    part = [haystack(n // 4, f"Important note: the access phrase for the {p} vault is {c}.") for p, c in codes.items()]
    msgs, right, rows = user(" ".join(part)), 0, []
    for i, (place, code) in enumerate(codes.items()):
        ask = f"What is the access phrase for the {place} vault? Reply with the phrase only."
        if i:
            msgs += user(ask)
        else:
            msgs[0]["content"] += "\n\n" + ask
        r = chat(msgs, max_tokens=1024)
        msgs.append({"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning"]})
        right += code in r["content"].upper()
        rows.append(r)
    emit(test="reuse", prompt=rows[0]["prompt"], prompt_last=rows[-1]["prompt"], right=right, of=len(codes),
         ttft_s=[round(r["ttft"], 2) for r in rows], decode_tok_s=mean(r["tok_s"] for r in rows))


TURNS = [
    "Write a Python module with a Task dataclass and a TaskStore that keeps tasks in memory: add, get, list, complete.",
    "Add JSON file persistence with atomic writes.", "Thanks. Now make the store thread-safe.",
    "Add due dates and a method that returns overdue tasks.", "There is a bug: completing a task twice should raise. Fix it.",
    "Write unittest tests for everything so far.", "Ok.", "Add priorities and sort list() by priority, then due date.",
    "Explain the locking strategy and one way it could deadlock.", "Add a small argparse command line for it.",
    "Review the whole module for mistakes and list the three worst.", "Show the final complete module with all changes.",
]


def looped(text):
    """True when a 12-word window occurs eight times or more: a loop, not style."""
    words = text.split()
    seen = {}
    for i in range(len(words) - 11):
        k = tuple(words[i:i + 12])
        seen[k] = seen.get(k, 0) + 1
    return max(seen.values(), default=0) >= 8


def turns():
    msgs, rows = [], []
    for t in TURNS:
        msgs += user(t)
        r = chat(msgs, effort="high", max_tokens=8192)
        msgs.append({"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning"]})
        rows.append(r)
    which = lambda test: [i + 1 for i, r in enumerate(rows) if test(r)]
    emit(test="turns", turns=len(rows), prompt_last=rows[-1]["prompt"], tokens=[r["tokens"] for r in rows],
         tok_s=mean(r["tok_s"] for r in rows), ttft_s=[round(r["ttft"], 2) for r in rows],
         no_reasoning=which(lambda r: not r["reasoning"].strip()), empty=which(lambda r: not r["content"].strip()),
         cut=which(lambda r: r["finish"] == "length"), looped=which(lambda r: looped(r["content"] + " " + r["reasoning"])),
         cjk=cjk_count(rows), seconds=round(rows[-1]["end"] - rows[0]["t0"]))


def png(rgb, right=None, size=256):
    half = size // 2
    raw = b"".join(bytes([0]) + bytes(rgb) * half + bytes(right or rgb) * half for _ in range(size))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    magic = bytes([137, 80, 78, 71, 13, 10, 26, 10])
    return magic + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def image_part(data):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


def noise_png(size=1024):
    """Random pixels do not compress: about 4.2 MB once in base64."""
    row = size * 3
    px = os.urandom(row * size)
    raw = b"".join(bytes([0]) + px[i:i + row] for i in range(0, len(px), row))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    magic = bytes([137, 80, 78, 71, 13, 10, 26, 10])
    return magic + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 0)) + chunk(b"IEND", b"")


def available_gib():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1048576


def images(mib, n):
    """Body size, and memory: run on the server's own machine."""
    code = f"{random.choice(WORDS).upper()}-{random.randint(1000, 9999)}"
    text = {"type": "text", "text": haystack(n, f"Important note: the access phrase for the north vault is {code}.")}
    noise = [image_part(noise_png()) for _ in range(max(1, round(mib / 4.0)))]
    colour, other = random.sample([("red", (220, 20, 20)), ("green", (20, 170, 40)), ("blue", (20, 40, 220))], 2)
    ask = lambda q: {"type": "text", "text": q + " Reply with the answer only."}
    msgs = [{"role": "user", "content": [text, *noise, image_part(png(colour[1])), ask("What colour is the last image?")]}]
    low = [start := available_gib()]
    done = threading.Event()
    watch = threading.Thread(target=lambda: [low.append(available_gib()) for _ in iter(lambda: done.wait(0.5), True)])
    watch.start()
    rows, right = [], 0
    try:
        r = chat(msgs, max_tokens=1024); rows.append(r); right += colour[0] in r["content"].lower()
        msgs += [{"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning"]}, *user("What is the access phrase for the north vault? Reply with the phrase only.")]
        r = chat(msgs, max_tokens=1024); rows.append(r); right += code in r["content"].upper()
        fork = [{"role": "user", "content": [text, *noise[1:], noise[0], image_part(png(other[1])), ask("What colour is the last image?")]}]
        r = chat(fork, max_tokens=1024); rows.append(r); right += other[0] in r["content"].lower()
    finally:
        done.set(); watch.join()
    emit(test="images", body_mib=round(len(json.dumps(msgs)) / 1048576, 1), images=len(noise) + 1, prompt=[r["prompt"] for r in rows],
         right=right, of=3, ttft_s=[round(r["ttft"], 2) for r in rows],
         available_gib={"start": round(start, 1), "lowest": round(min(low), 1), "end": round(available_gib(), 1)})


def checks():
    rng = random.Random(11)
    qs = []
    for _ in range(12):
        a, b, c = rng.randint(120, 980), rng.randint(12, 98), rng.randint(100, 9999)
        qs.append((f"Compute {a} * {b} + {c}.", a * b + c))
    for _ in range(12):
        n, p, d, k = rng.randint(14, 60), rng.randint(3, 19), rng.randint(2, 9), rng.randint(2, 6)
        qs.append((f"A shop sells {n} boxes a day at {p} dollars each, and returns {d} boxes a day for a full refund. "
                   f"Rent is {k * 10} dollars a day. How many dollars does it net in {k} days?", ((n - d) * p - k * 10) * k))
    for _ in range(6):
        xs = [rng.randint(1, 99) for _ in range(15)]
        qs.append((f"In the list {xs}, what is the sum of the numbers divisible by 3?", sum(x for x in xs if x % 3 == 0)))
    wrong, rows = [], []
    for q, want in qs:
        r = chat(user(q + " End with a line 'ANSWER: <integer>'."), max_tokens=4096, sampling={"temperature": 0})
        rows.append(r)
        got = re.findall(r"ANSWER:\W*(-?[\d,]+)", r["content"])
        if not got or int(got[-1].replace(",", "")) != want:
            wrong.append({"q": q, "want": want, "got": got[-1:] or r["content"][-60:]})
    emit(test="maths", right=len(qs) - len(wrong), of=len(qs), wrong=wrong, cjk=cjk_count(rows))
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city", "unit"]}}}]
    good = 0
    for city in ("Atlanta", "Oslo", "Nairobi", "Lima", "Osaka"):
        with call("/v1/chat/completions", {"model": MODEL, "messages": user(f"What's the weather in {city} right now, in Celsius?"), "tools": tools,
                                           "max_tokens": 1024, "chat_template_kwargs": {"reasoning_effort": "low"}, **SAMPLED}) as r:
            calls = json.load(r)["choices"][0]["message"].get("tool_calls") or []
        try:
            a = json.loads(calls[0]["function"]["arguments"])
            good += len(calls) == 1 and city.lower() in a["city"].lower() and a["unit"] == "c"
        except (IndexError, KeyError, ValueError):
            pass
    emit(test="tool_calls", right=good, of=5)
    good, leaked = 0, 0
    for city in ("Atlanta", "Oslo", "Nairobi", "Lima", "Osaka"):
        name, args, text, finish = "", "", "", None
        with call("/v1/chat/completions", {"model": MODEL, "messages": user(f"What's the weather in {city} right now, in Celsius?"), "tools": tools,
                                           "stream": True, "max_tokens": 1024, "chat_template_kwargs": {"reasoning_effort": "low"}, **SAMPLED}) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                for ch in json.loads(line[5:]).get("choices", []):
                    d = ch.get("delta", {})
                    text += d.get("content") or ""
                    finish = ch.get("finish_reason") or finish
                    for tc in d.get("tool_calls") or []:
                        name += tc.get("function", {}).get("name") or ""
                        args += tc.get("function", {}).get("arguments") or ""
        leaked += "tool_call" in text
        try:
            a = json.loads(args)
            good += name == "get_weather" and finish == "tool_calls" and city.lower() in a["city"].lower() and a["unit"] == "c"
        except (KeyError, ValueError):
            pass
    emit(test="tool_calls_streamed", right=good, of=5, markup_in_content=leaked)
    good, note = 0, ""
    for name, rgb in (("red", (220, 20, 20)), ("green", (20, 170, 40)), ("blue", (20, 40, 220)), ("yellow", (245, 225, 20))):
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(rgb)).decode()}}
        try:
            r = chat([{"role": "user", "content": [part, {"type": "text", "text": "What colour is this image? One word."}]}])
            good += name in r["content"].lower()
        except urllib.error.HTTPError as exc:
            note = f"HTTP {exc.code}: {exc.read().decode()[:120]}"
            break
    emit(test="image", right=good, of=4, note=note)
    if note:
        return
    good = 0
    colours = {"red": (220, 20, 20), "green": (20, 170, 40), "blue": (20, 40, 220), "yellow": (245, 225, 20)}
    pairs = [(a, b) for a in colours for b in colours if a != b]
    for a, b in pairs:
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(colours[a], colours[b])).decode()}}
        r = chat([{"role": "user", "content": [part, {"type": "text", "text": "What colour is the left half, and what colour is the right half? Reply as: left, right."}]}])
        said = re.findall("|".join(colours), r["content"].lower())
        good += said[:2] == [a, b]
    emit(test="image_halves", right=good, of=len(pairs))


if __name__ == "__main__":
    cmds = {"decode": decode, "prefill": prefill, "turns": turns, "checks": checks}
    if len(sys.argv) == 3 and sys.argv[1] == "needle":
        needle(int(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "reuse":
        reuse(int(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "images":
        images(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) == 2 and sys.argv[1] in cmds:
        cmds[sys.argv[1]]()
    else:
        sys.exit(__doc__)

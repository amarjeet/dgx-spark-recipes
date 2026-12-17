#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fetch and verify the pinned ALDRISE sidecars into a plain directory.

Not the Hugging Face cache: the engine's asset check resolves every sidecar and
refuses one whose real path is outside QUANT_CAL, which a hub-cache symlink is.
Stdlib only. Resumes *.partial files; a file takes its final name only after
its size and SHA-256 match the manifest.

Usage: download_sidecars.py --manifest M.json --dest DIR [--variants osaq295,mip1]
                            [--workers N] [--verify-only | --list]
"""
import argparse, concurrent.futures, hashlib, json, os, shutil, sys, time, urllib.error, urllib.request


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()


def fetch(url, dest, item, token):
    if os.path.exists(dest) and os.path.getsize(dest) == item["bytes"] and sha256_file(dest) == item["sha256"]:
        print(f"  have {item['path']}", flush=True)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    partial = dest + ".partial"
    for attempt in range(20):
        have = os.path.getsize(partial) if os.path.exists(partial) else 0
        if have > item["bytes"]:
            os.remove(partial); have = 0
        if have == item["bytes"]:
            break
        request = urllib.request.Request(url, headers={"User-Agent": "dgx-spark-recipes"})
        # Unredirected: the Hub redirects to a CDN, which must not get the token.
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                mode = "ab" if have and response.status == 206 else "wb"
                with open(partial, mode) as out:
                    since = 0
                    while block := response.read(4 << 20):
                        out.write(block); since += len(block)
                        if since >= 256 << 20:   # keep the page cache from filling the shared pool
                            out.flush(); os.fdatasync(out.fileno())
                            os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED); since = 0
        except (urllib.error.URLError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                raise
            print(f"  retry {item['path']}: {exc}", flush=True)
            time.sleep(min(30, 2 + attempt * 2))
    actual = sha256_file(partial)
    if actual != item["sha256"]:
        os.remove(partial)
        raise OSError(f"sha256 mismatch ({actual[:12]})")
    os.replace(partial, dest)
    print(f"  OK   {item['path']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--variants", default="osaq295")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--list", action="store_true", help="print path and size of the selected files")
    args = parser.parse_args()
    manifest = json.load(open(args.manifest))
    wanted = set(args.variants.split(","))
    unknown = wanted - {f["variant"] for f in manifest["files"] if f["variant"]}
    if unknown:
        sys.exit(f"error: unknown variant(s): {', '.join(sorted(unknown))}")
    files = [f for f in manifest["files"] if not f["variant"] or f["variant"] in wanted]
    if args.list:
        for f in files:
            print(f["path"], f["bytes"])
        return 0
    print(f"{manifest['repo']} @ {manifest['revision'][:12]}: {len(files)} files, "
          f"{sum(f['bytes'] for f in files) / 2**30:.1f} GiB -> {args.dest}", flush=True)
    errors = []

    def one(item):
        dest = os.path.join(args.dest, item["path"])
        try:
            if args.verify_only:
                if os.path.getsize(dest) != item["bytes"] or sha256_file(dest) != item["sha256"]:
                    raise OSError("size or sha256 mismatch")
            else:
                fetch(f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/{item['path']}",
                      dest, item, os.environ.get("HF_TOKEN", ""))
        except OSError as exc:
            errors.append(f"{item['path']}: {exc}")

    if not args.verify_only:
        os.makedirs(args.dest, exist_ok=True)
        missing = sum(f["bytes"] for f in files if not os.path.exists(os.path.join(args.dest, f["path"])))
        free = shutil.disk_usage(args.dest).free
        if free < missing + manifest["reserve_bytes"]:
            sys.exit(f"error: {missing / 2**30:.1f} GiB to fetch plus the reserve, {free / 2**30:.1f} GiB free")
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, sorted(files, key=lambda f: -f["bytes"])))
    for line in errors:
        print(f"  FAIL {line}")
    print("FAILED" if errors else "all files verified")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

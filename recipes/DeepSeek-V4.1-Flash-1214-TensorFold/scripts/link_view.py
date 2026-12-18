#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 amarjeet
"""Expose a pinned hub snapshot as a plain directory of hard links.

Upstream bind-mounts the weights directory into its containers. A hub
snapshot is relative symlinks into ../../blobs, which point nowhere inside
such a mount; a hard link is the blob itself (same inode), so the view costs
no disk and the hub cache stays the only copy.

Usage:
  link_view.py MANIFEST SNAPSHOT_DIR VIEW_DIR           build or repair VIEW_DIR
  link_view.py MANIFEST SNAPSHOT_DIR VIEW_DIR --check   verify it, change nothing

Exit 0 when every manifest file is in VIEW_DIR, the right size, and the same
inode as the snapshot's blob; 1 otherwise.
"""
import json
import os
import sys


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    if len(args) != 3:
        sys.exit(__doc__)
    manifest, snapshot, view = args
    files = json.load(open(manifest))["files"]
    bad = linked = 0
    for item in files:
        src = os.path.join(snapshot, item["path"])
        dst = os.path.join(view, item["path"])
        try:
            blob = os.path.realpath(src, strict=True)
        except OSError:
            print(f"missing in snapshot: {item['path']}")
            bad += 1
            continue
        if os.path.getsize(blob) != item["bytes"]:
            print(f"wrong size in snapshot: {item['path']}")
            bad += 1
            continue
        if os.path.lexists(dst) and not os.path.islink(dst) and os.path.samefile(blob, dst):
            continue
        if check:
            print(f"not linked: {item['path']}")
            bad += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.lexists(dst):
            os.remove(dst)
        os.link(blob, dst)
        linked += 1
    if not check:
        print(f"{view}: {len(files) - bad} of {len(files)} files linked ({linked} new)")
    sys.exit(1 if bad else 0)


main()

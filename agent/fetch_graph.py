"""Download only pinned model assets. No remote Python code."""

import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

MODEL = "HKUST-DSAIL/Graph-R1-1.5B"
REV = "9b1a619f0adba5734f64230dc2ff531f2ab5116d"
FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "model.safetensors",
)


def fetch(dest):
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest).free < 12 * 2**30:
        raise OSError("Keep sufficient free space")
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{MODEL}?blobs=true", timeout=30
    ) as f:
        info = json.load(f)
    if info["sha"] != REV:
        raise ValueError("Review upstream revision before updating")
    metadata = {x["rfilename"]: x for x in info["siblings"]}
    for name in FILES:
        meta = metadata[name]
        target = dest / name
        part = target.with_suffix(".part" + target.suffix)
        size = meta["size"]

        def valid(path):
            if not path.exists() or path.stat().st_size != size:
                return False
            if "lfs" in meta:
                with path.open("rb") as f:
                    return (
                        hashlib.file_digest(f, "sha256").hexdigest()
                        == meta["lfs"]["sha256"]
                    )
            return (
                hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
                == meta["blobId"]
            )

        if valid(target):
            continue
        for attempt in range(5):
            try:
                start = (
                    part.stat().st_size
                    if part.exists() and part.stat().st_size < size
                    else 0
                )
                req = urllib.request.Request(
                    f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}",
                    headers={"Range": f"bytes={start}-"} if start else {},
                )
                with (
                    urllib.request.urlopen(req, timeout=65) as f,
                    part.open("ab" if f.status == 206 else "wb") as out,
                ):
                    shutil.copyfileobj(f, out, length=2**20)
                if valid(part):
                    os.replace(part, target)
                    print(name, size, "verified", flush=True)
                    break
                print("incomplete", name, part.stat().st_size, flush=True)
            except OSError as e:
                print(name, type(e).__name__, getattr(e, "code", None), flush=True)
            time.sleep(2 + attempt)
        else:
            raise RuntimeError(name)


if __name__ == "__main__":
    import sys

    fetch(Path(sys.argv[1]))

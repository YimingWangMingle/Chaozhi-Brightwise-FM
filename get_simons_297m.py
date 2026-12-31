"""Download just the two official Simons-297M inference files, with pinned digests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import hashlib
import time
import urllib.request

REPO = "abel-lab/Simons-297M"
REV = "0a888f99c999740f85e6437915b0a5055eb99ed7"
BASE = "https://huggingface.co/" + REPO + "/resolve/" + REV + "/"
ROOT = Path("artifacts/Simons-297M")
SHA = "719cd65ac2ac9d83588552e801aadb1043cbf967c7b545caae49e2dc0d05751d"


def verify(path):
    if path.name.startswith("config.json"):
        data = path.read_bytes()
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == "0d7c9e0e758469f6350438bdb96caec585291da5"
    if path.stat().st_size != 1188934440:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA


SIZE = 1188934440


def part(span):
    start, end = span
    tmp = ROOT / f"chunk-{start}-{end}.part"
    if tmp.is_file() and tmp.stat().st_size == end-start:
        return tmp
    for attempt in range(5):
        try:
            req = urllib.request.Request(BASE + "model.safetensors",
                                         headers={"Range": f"bytes={start}-{end-1}"})
            with urllib.request.urlopen(req, timeout=100) as src:
                if src.status != 206 or src.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
                    raise OSError("Unexpected content range")
                with tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=2**20)
            if tmp.stat().st_size == end-start:
                print("Segment", start, end, flush=True)
                return tmp
        except OSError as e:
            print("Retry", start, type(e).__name__, getattr(e, "code", ""), flush=True)
        time.sleep(2**attempt)
    raise RuntimeError(f"Could not fetch segment beginning at {start}")


def download():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = ROOT / "config.json"
    if not cfg.exists():
        with urllib.request.urlopen(BASE+"config.json", timeout=60) as src:
            cfg.write_bytes(src.read())
    if not verify(cfg):
        raise ValueError("Simons config digest mismatch")
    out = ROOT / "model.safetensors"
    if out.exists():
        if not verify(out):
            raise ValueError("Existing weight digest mismatch")
        return
    prefix = ROOT / "model.safetensors.part"
    start = prefix.stat().st_size if prefix.exists() else 0
    if start > SIZE:
        raise ValueError("Invalid partial file")
    width = 16 * 2**20
    spans = [(i, min(i+width, SIZE)) for i in range(start, SIZE, width)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(part, spans))
    tmp = ROOT / "model.safetensors.assembling"
    with tmp.open("wb") as f:
        for p in ([prefix] if start else []) + chunks:
            with p.open("rb") as src:
                shutil.copyfileobj(src, f, length=2**20)
    if not verify(tmp):
        raise ValueError("Simons weight digest mismatch")
    tmp.replace(out)
    for chunk in chunks:
        chunk.unlink()
    print("Verified", out, SHA, flush=True)


if __name__ == "__main__":
    download()

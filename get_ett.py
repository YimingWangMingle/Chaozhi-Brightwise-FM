"""Download ETT files for held-out comparisons only. The trainer does not read this directory."""
from pathlib import Path
import hashlib
import time
import urllib.request

REV = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
ROOT = Path("inputs/eval-ett")
NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
HASHES = {
    "ETTh1": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    "ETTm1": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
    "ETTm2": "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd",
}


def fetch(name):
    url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{REV}/ETT-small/{name}.csv"
    p = ROOT / (name + ".csv")
    if not p.is_file():
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=50) as response:
                    data = response.read()
                if data.splitlines()[0].strip() != b"date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT":
                    raise ValueError("Unexpected CSV header")
                tmp = p.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(p)
                break
            except OSError as e:
                print("Retry", name, type(e).__name__, getattr(e, "code", ""), flush=True)
                time.sleep(2 ** attempt)
    data = p.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"File hash mismatch for {name}")
    print(name, len(data.splitlines()) - 1, HASHES[name], flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    for name in NAMES:
        fetch(name)

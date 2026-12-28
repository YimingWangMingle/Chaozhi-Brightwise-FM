"""Build the train-only Simons input and physically separate UCI holdouts."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import get_simons as corpus
from brightwise.hydraulics import SOURCE, digest

UCI = Path("inputs/uci")
DATA = Path("data")
SOURCES = {374: "uci-appliances", 849: "uci-tetouan", 322: "uci-gas-10hz", 447: SOURCE}


def check(value, reason):
    if not value:
        raise ValueError(str(reason))


def row(source, identifier, freq, domain, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    channels, length = x.shape
    check(0 < channels <= 32 and length > 512 and np.isfinite(x).all(), (identifier, x.shape))
    flat = pa.array(x.ravel(), type=pa.float32())
    matrix = pa.ListArray.from_arrays(np.arange(channels + 1, dtype=np.int32) * length, flat)
    return pa.table(dict(item_id=[identifier], source=[source], freq=[freq], domain=[domain],
                         subdomain=[source], target=pa.ListArray.from_arrays([0, channels], matrix)))


def write_split(root, k, train, holdout):
    for rows, sub, split in ((train, "univariate", "train"), (holdout, "holdout", "validation")):
        folder = root / sub / SOURCES[k]
        folder.mkdir(parents=True)
        pq.write_table(pa.concat_tables(rows), folder / (split + "-00000.parquet"), compression="zstd")


def energy(root, k):
    source = SOURCES[k]
    frame = pd.read_csv(UCI / f"{k}.zip")
    stamp = pd.to_datetime(frame.iloc[:, 0], format=("%Y-%m-%d %H:%M:%S" if k == 374 else "%m/%d/%Y %H:%M"))
    check(stamp.diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all(), (source, "irregular grid"))
    frame = frame.iloc[:, 1:]
    if k == 374:
        frame = frame.drop(columns=["rv1", "rv2"])
        check(frame.columns[0] == "Appliances" and len(frame) == 19735, source)
    else:
        columns = list(frame.columns)
        check(len(frame) == 52416 and all("Power Consumption" in c for c in columns[-3:]), source)
        frame = frame[columns[-3:] + columns[:-3]]
    x = frame.to_numpy(dtype=np.float32).T
    cut = x.shape[1] - 4032
    write_split(root, k, [row(source, source + "-train", "10min", "energy", x[:, :cut])],
                [row(source, source + "-test", "10min", "energy", x[:, cut:])])
    return dict(channels=len(x), train_steps=cut, holdout_steps=4032)


def gas(root):
    source = SOURCES[322]
    train, holdout, records = [], [], {}
    with ZipFile(UCI / "322.zip") as archive:
        for filename in ["ethylene_CO.txt", "ethylene_methane.txt"]:
            values, previous = [], -np.inf
            with archive.open(filename) as f:
                for chunk in pd.read_csv(f, sep=r"\s+", skiprows=1, header=None,
                                         chunksize=100000, dtype=np.float64):
                    a = chunk.to_numpy()
                    check(a.shape[1] == 19 and np.isfinite(a).all(), filename)
                    check(a[0, 0] >= previous and np.all(np.diff(a[:, 0]) >= 0), "time order")
                    previous = a[-1, 0]
                    # 100000 is divisible by 10. Only the final partial bin can be discarded.
                    n = len(a) // 10 * 10
                    if n:
                        values.append(a[:n, 3:].reshape(-1, 10, 16).mean(1).astype(np.float32))
            x = np.concatenate(values).T
            cut = x.shape[1] * 9 // 10
            name = Path(filename).stem
            records[name] = dict(channels=len(x), train_steps=cut, holdout_steps=x.shape[1]-cut)
            # Simons can stitch adjacent training segments by their @offset suffix.
            for begin in range(0, cut, 65536):
                end = min(begin + 65536, cut)
                if cut-end <= 512:
                    end = cut
                train.append(row(source, f"{name}@{begin}", "100ms", "industry", x[:, begin:end]))
                if end == cut:
                    break
            holdout.append(row(source, name + "-test", "100ms", "industry", x[:, cut:]))
    write_split(root, 322, train, holdout)
    return records


def inventory(root):
    files = {}
    for p in sorted(root.rglob("*.parquet")):
        key = p.relative_to(root).as_posix()
        pf = pq.ParquetFile(p)
        check(pf.metadata.num_rows > 0, key)
        check({"item_id", "source", "freq", "target"}.issubset(pf.schema_arrow.names), key)
        if key.startswith("holdout/"):
            check(p.name.startswith("validation-"), key)
        else:
            check(key.startswith(("univariate/", "covariates/")) and p.name.startswith("train-"), key)
        files[key] = {"rows": pf.metadata.num_rows, "sha256": digest(p)}
    return files


def verify(root):
    metadata = json.loads((root / "manifest.json").read_text())
    files = inventory(root)
    check(files == metadata["files"], "Unexpected, missing or modified Parquet inputs")
    pinned = json.loads((CODE / "simons_files.json").read_text())
    expected = {r["rfilename"] for r in pinned if r["rfilename"].endswith(".parquet")}
    for name in SOURCES.values():
        expected.update((f"univariate/{name}/train-00000.parquet", f"holdout/{name}/validation-00000.parquet"))
    check(files.keys() == expected, "Corpus selection changed")
    for r in pinned:
        if r["rfilename"] in files:
            check(corpus.verify(root / r["rfilename"], r), r["rfilename"])
    check(metadata["uci_sha256"] == json.loads((CODE/"uci_sha256.json").read_text()), "UCI revisions")
    check(metadata["simons_revision"] == corpus.REV, "Simons revision")
    for prefix in ("univariate/", "covariates/", "holdout/"):
        rows = [v["rows"] for k, v in files.items() if k.startswith(prefix)]
        print(prefix, len(rows), "files", sum(rows), "rows", flush=True)
    return metadata


def prepare(root):
    pins = json.loads((CODE / "uci_sha256.json").read_text())
    for k in SOURCES:
        check(digest(UCI / f"{k}.zip") == pins[str(k)], k)
    for r in json.loads((CODE / "simons_files.json").read_text()):
        key = r["rfilename"]
        p = Path("inputs/simons") / key
        check(corpus.match(key) and corpus.verify(p, r), key)
        if key.endswith(".parquet"):
            dst = root / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, dst)
    additions = {str(k): energy(root, k) for k in (374, 849)}
    additions["322"] = gas(root)
    subprocess.run([sys.executable, CODE / "brightwise/hydraulics.py", UCI/"447.zip",
                    root/"univariate"], check=True)
    out = root/"holdout"/SOURCE
    out.mkdir(parents=True)
    val = root/"univariate"/SOURCE/"validation-00000.parquet"
    val.rename(out / val.name)
    additions["447"] = dict(channels=7, train_cycles=1984, holdout_cycles=221, steps_per_cycle=6000)
    manifest = dict(simons_revision=corpus.REV, uci_sha256=pins, additions=additions, files=inventory(root))
    (root/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the approved input changed")
    args = parser.parse_args()
    if args.check or DATA.exists():
        verify(DATA)
    else:
        with tempfile.TemporaryDirectory(dir=".") as temporary:
            stage = Path(temporary)/"data"
            prepare(stage)
            stage.rename(DATA)
    print("Verified", digest(DATA/"manifest.json"))

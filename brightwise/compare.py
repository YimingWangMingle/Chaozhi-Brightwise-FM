"""Paired, frozen-weight evaluation on the original UCI holdouts and a separate ETT set."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "vendor/simons/src")]
import get_ett
import get_simons_297m as upstream
from brightwise.evaluate import TASKS, Simons, check, digest, score_windows, windows

BW = "BrightWise-100M"
REF = "Simons-297M"
GROUPS = {"UCI": [str(k) for k in TASKS], "ETT": list(get_ett.NAMES)}


def ett(name):
    # Use the 16-20 month ETT test interval (30 days/month) with disjoint target blocks.
    path = get_ett.ROOT / f"{name}.csv"
    check(digest(path) == get_ett.HASHES[name], name)
    frame = pd.read_csv(path)
    scale = 4 if name.startswith("ETTm") else 1
    delta = pd.Timedelta(minutes=60 // scale)
    check(pd.to_datetime(frame.date).diff().iloc[1:].eq(delta).all(), "ETT time grid")
    values = frame.drop(columns="date").to_numpy(dtype=np.float32).T
    month = 30 * 24 * scale
    check(len(values) == 7 and values.shape[1] >= 20 * month and np.isfinite(values).all(), name)
    for t in range(16 * month, 20 * month, 96):
        yield values[:, t-512:t], values[:, t:t+96]


def prepare(report):
    manifest = Path("data/manifest.json")
    check(digest(manifest) == report["corpus_sha256"], "Corpus mismatch")
    files = json.loads(manifest.read_text())["files"]
    for name, spec in files.items():
        if name.startswith("holdout/"):
            check(digest(Path("data") / name) == spec["sha256"], name)
    samples = {}
    for group, keys in GROUPS.items():
        for name in keys:
            pairs = windows(int(name)) if group == "UCI" else ett(name)
            x, y = (np.vstack(z) for z in zip(*pairs))
            expected = (report["datasets"][name]["series_windows"] if group == "UCI"
                        else (840 if name.startswith("ETTm") else 210))
            check(len(x) == len(y) == expected, "Unexpected sample count")
            samples[name] = x, y
    return samples


@torch.inference_mode()
def latency(model, values, device):
    # Same 16 histories and 96-step horizon. Excludes disk I/O and model loading.
    x = torch.tensor(values[:16], device=device)
    timings = []
    for i in range(13):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.forecast(x, horizon=96)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= 3:
            timings.append((time.perf_counter() - t0)*1000)
    return float(np.median(timings))


def run(device, output):
    folder = Path("artifacts") / BW
    prior = json.loads((folder/"evaluation.json").read_text())
    check(prior["accepted"] and not prior["smoke"], "Use a final accepted export")
    check(digest(folder/"model.safetensors") == prior["weights_sha256"], BW)
    check(digest(folder/"config.json") == prior["config_sha256"], BW)
    for filename in ("model.safetensors", "config.json"):
        check(upstream.verify(upstream.ROOT / filename), filename)
    table = prepare(prior)
    models = {}
    for name in (BW, REF):
        path = Path("artifacts") / name
        model = Simons.from_pretrained(path.resolve(), device=device)
        n = sum(p.numel() for p in model.parameters())
        print("Loaded", name, n, flush=True)
        models[name] = record = dict(parameters=n, weights_sha256=digest(path/"model.safetensors"),
                                     config_sha256=digest(path/"config.json"), datasets={})
        record["median_ms_16x4096_to_96"] = latency(model, table["322"][0], device)
        for dataset, (x, y) in table.items():
            scores = score_windows(model, x, y)
            record["datasets"][dataset] = scores
            print(name, dataset, "MAE", scores["mae"], "relative", scores["relative_mae"], flush=True)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    summary = {}
    for group, keys in GROUPS.items():
        means = {}
        for model_name in (BW, REF):
            scores = [models[model_name]["datasets"][k] for k in keys]
            means[model_name] = float(np.mean([s["relative_mae"] for s in scores]))
        for k in keys:
            a, b = [models[m]["datasets"][k] for m in (BW, REF)]
            check(a["persistence_mae"] == b["persistence_mae"] and a["persistence_mae"] > 0, k)
        summary[group] = dict(macro_relative_mae=means, windows=sum(s["series_windows"] for s in scores),
                              brightwise_change_pct=100*(means[BW]/means[REF]-1))
    drift = max(abs(models[BW]["datasets"][key]["relative_mae"] - prior["datasets"][key]["relative_mae"])
                for key in GROUPS["UCI"])
    results = dict(models=models, summary=summary, groups=GROUPS,
                   reference_repo=upstream.REPO, reference_revision=upstream.REV,
                   ett_revision=get_ett.REV, ett_sha256={n:digest(get_ett.ROOT / f"{n}.csv") for n in get_ett.NAMES},
                   corpus_sha256=prior["corpus_sha256"], device=torch.cuda.get_device_name() if device=="cuda" else "cpu",
                   torch_version=str(torch.__version__), batch_size=16, max_original_relative_mae_drift=drift)
    print(json.dumps(summary), "drift", drift)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("artifacts/comparison.json"))
    args = parser.parse_args()
    run(args.device, args.output)

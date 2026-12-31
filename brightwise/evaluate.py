"""Evaluate chronological UCI holdouts. Only a verified final export can pass."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "vendor/simons/src")]
from brightwise.pipeline import PLAN
from brightwise.prepare import DATA, SOURCES, check, digest, verify
from simons import Simons

# Number of independent target channels, history, horizon.
TASKS = {374: (1, 2016, 144), 849: (3, 2016, 144), 322: (16, 4096, 96), 447: (7, 4096, 128)}
COUNT = 100_082_976


def windows(k, smoke=False):
    v, length, h = TASKS[k]
    p = DATA / "holdout" / SOURCES[k] / "validation-00000.parquet"
    for batch in pq.ParquetFile(p).iter_batches(batch_size=1, columns=["target"]):
        variates = batch.column(0)[0].values
        x = variates.values.to_numpy().reshape(len(variates), -1)[:v]
        check(len(x) == v and x.shape[1] >= length + h, "Unexpected holdout shape")
        if k == 447:
            cuts = [length]  # same point in each independent hydraulic cycle
        elif k == 322:
            cuts = np.linspace(length, x.shape[1]-h, 10, dtype=int)
        else:
            cuts = range(length, x.shape[1]-h+1, h)
        for t in cuts:
            yield x[:, t-length:t], x[:, t:t+h]
            if smoke:
                return


def measure(model, k, smoke=False):
    history, labels = zip(*windows(k, smoke))
    return score_windows(model, np.vstack(history), np.vstack(labels))


@torch.inference_mode()
def score_windows(model, x, y):
    """Score paired univariate histories and futures using the original acceptance protocol."""
    check(x.ndim == y.ndim == 2 and len(x) == len(y) > 0, "Invalid paired window shape")
    length, h = x.shape[1], y.shape[1]
    preds = []
    for start in range(0, len(x), 16):
        part = torch.tensor(x[start:start+16])
        q = model.forecast(part, horizon=h)
        check(q.shape == (len(part), h, 9) and torch.isfinite(q).all().item(), "Invalid forecast")
        preds.append(q.cpu().numpy())
    q = np.concatenate(preds)
    err = np.abs(q[..., 4] - y).mean(dtype=np.float64)
    naive = np.abs(x[:, -1:] - y).mean(dtype=np.float64)
    coverage = ((q[..., 0] <= y) & (y <= q[..., -1])).mean()
    weights = np.arange(1, 10) / 10
    pinball = np.maximum(weights * (y[..., None] - q), (weights-1) * (y[..., None] - q)).mean()
    check(np.isfinite([err, naive, coverage, pinball]).all(), "Non-finite scores")
    return dict(series_windows=len(y), history=length, horizon=h, mae=float(err),
                persistence_mae=float(naive), relative_mae=float(err/max(naive, 1e-12)),
                coverage_10_90=float(coverage), mean_pinball=float(pinball))


def confirm_training(model, folder):
    check(folder.resolve() == Path("artifacts/BrightWise-100M").resolve(), "Not final folder")
    stages = {}
    paths = {}
    for name, goal in PLAN:
        stage = Path("runs")/("stage"+name)
        cfg = digest(CODE/"configs"/("stage"+name+".yaml"))
        check(cfg == (stage/"recipe.sha256").read_text(), "Training configuration changed")
        checkpoint = sorted(stage.glob("try-*/checkpoint.pt"))[-1]
        obj = torch.load(checkpoint, map_location="meta", weights_only=True, mmap=True)
        check(obj["step"] == goal and obj["format"] == "simons-train-1", ("Incomplete", name))
        check(bool(obj["optimizer"]), "Missing training state")
        stages[name] = dict(final_step=goal, config_sha256=cfg)
        paths[name] = checkpoint
    soup = torch.load("runs/blended/checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
    check(soup["merge"]["wise_alpha"] == .5 and
          soup["merge"]["sha256"] == [digest(paths[n]) for n in ("3", "4")], "Unexpected blend")
    check(model.config.to_dict() == soup["model_config"], "Export configuration mismatch")
    actual = model.state_dict()
    check(actual.keys() == soup["model"].keys(), "Export keys mismatch")
    for key, tensor in soup["model"].items():
        check(torch.equal(actual[key].cpu(), tensor), ("Export value mismatch", key))
    return stages


def report(folder, smoke, device):
    verify(DATA)
    model = Simons.from_pretrained(folder.resolve(), device=device)
    count = sum(p.numel() for p in model.parameters())
    check(count == COUNT, ("Parameter count", count))
    check(all(torch.isfinite(p).all().item() for p in model.parameters()), "Non-finite weights")
    stages = {} if smoke else confirm_training(model, folder)
    results = {}
    for k in TASKS:
        results[str(k)] = measure(model, k, smoke)
        print(k, results[str(k)], flush=True)
    score = float(np.mean([r["relative_mae"] for r in results.values()]))
    accepted = not smoke and score < 1.0
    stats = dict(name="BrightWise-100M", parameters=count, smoke=smoke, accepted=accepted,
                 stages=stages, macro_relative_mae=score, datasets=results,
                 corpus_sha256=digest(DATA/"manifest.json"),
                 weights_sha256=digest(folder/"model.safetensors"),
                 config_sha256=digest(folder/"config.json"))
    target = folder/("smoke.json" if smoke else "evaluation.json")
    target.write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")
    if smoke:
        print("SMOKE ONLY. Ineligible for publication.")
        return
    check(accepted, "Forecast does not beat persistence on macro relative MAE. Review before release.")
    shutil.copyfile(CODE/"NOTICE", folder/"NOTICE")
    shutil.copyfile(CODE/"LICENSE", folder/"LICENSE")
    shutil.copyfile(CODE/"docs"/"sources.md", folder/"SOURCES.md")
    shutil.copyfile("inputs/simons/NOTICE.md", folder/"SIMONS_DATA_NOTICE.md")
    shutil.copyfile(DATA/"manifest.json", folder/"corpus.json")
    print("Accepted", score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    report(args.model, args.smoke, args.device)

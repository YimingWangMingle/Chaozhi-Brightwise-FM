"""Forecast one numeric CSV column in time order or try the built-in periodic example."""
import argparse
import csv
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor/simons/src"))
from simons import Simons


def read_series(file, column):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or rows.fieldnames.count(column) != 1:
            raise ValueError(f"Expected one column named {column!r}, found {rows.fieldnames}")
        values = []
        for row in rows:
            raw = (row.get(column) or "").strip()
            try:
                value = float(raw) if raw else math.nan
            except ValueError as exc:
                raise ValueError(f"Non-numeric value at CSV line {rows.line_num}") from exc
            if math.isinf(value):
                raise ValueError(f"Infinite value at CSV line {rows.line_num}")
            values.append(value)
    return torch.tensor(values, dtype=torch.float32).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(ROOT / "artifacts/BrightWise-100M"),
                        help="Local directory or Hugging Face repository ID")
    parser.add_argument("--csv", type=Path, help="CSV with a header, oldest observation first")
    parser.add_argument("--column", default="value", help="Target column in the CSV file")
    parser.add_argument("--horizon", type=int, default=96, help="Number of future observations")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.horizon <= 0:
        parser.error("--horizon must be positive")
    x = (read_series(args.csv, args.column) if args.csv else
         torch.sin(torch.arange(2048)[None, :] * (2 * torch.pi / 144)))
    model = Simons.from_pretrained(args.model, device=args.device)
    x = x[:, -model.config.context_length:]
    if not torch.isfinite(x).any() or torch.isinf(x).any():
        parser.error("Provide finite observations in the most recent context")
    with torch.inference_mode():
        q = model.forecast(x, horizon=args.horizon)
    if q.shape != (1, args.horizon, 9) or not torch.isfinite(q).all():
        raise RuntimeError("Unexpected forecast values or dimensions")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["step", "p10", "p50", "p90"])
    for step, values in enumerate(q[0, :, [0, 4, 8]].cpu().tolist(), start=1):
        out.writerow([step, *values])


if __name__ == "__main__":
    main()

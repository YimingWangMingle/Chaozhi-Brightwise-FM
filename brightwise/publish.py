"""Publish an accepted local release to the authenticated personal Hugging Face account."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

CODE = Path(__file__).resolve().parents[1]
FILES = ("model.safetensors", "config.json", "evaluation.json", "corpus.json", "NOTICE",
         "LICENSE", "SOURCES.md", "SIMONS_DATA_NOTICE.md")
GOALS = {"1": 20240, "1-ext": 36000, "2": 6000, "3": 55000, "4": 55000}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(cond, message):
    if not cond:
        raise ValueError(message)


def validate(folder):
    for name in FILES:
        require((folder/name).is_file() and not (folder/name).is_symlink(), f"Missing or linked {name}")
    report = json.loads((folder/"evaluation.json").read_text())
    require(report["accepted"] is True and report["smoke"] is False, "Not accepted")
    require(report["parameters"] == 100082976 and report["name"] == "BrightWise-100M", "Wrong model")
    require(set(report["datasets"]) == {"322", "374", "447", "849"}, "Missing test")
    scores = []
    counts = {"322": 320, "374": 14, "447": 1547, "849": 42}
    for k, r in report["datasets"].items():
        require(r["series_windows"] == counts[k], "Incomplete holdout")
        require(all(math.isfinite(x) and x >= 0 for x in r.values()), "Invalid metric")
        scores.append(r["mae"]/max(r["persistence_mae"], 1e-12))
        require(math.isclose(scores[-1], r["relative_mae"]), "Inconsistent relative MAE")
    score = sum(scores) / len(scores)
    require(score < 1 and math.isclose(score, report["macro_relative_mae"]), "Quality gate failed")
    for k, step in GOALS.items():
        stage = report["stages"][k]
        require(stage["final_step"] == step, "Incomplete training")
        require(sha(CODE/"configs"/f"stage{k}.yaml") == stage["config_sha256"], "Recipe mismatch")
    for filename, key in (("model.safetensors", "weights_sha256"), ("config.json", "config_sha256"),
                          ("corpus.json", "corpus_sha256")):
        require(sha(folder/filename) == report[key], f"Digest mismatch for {filename}")
    return report


def card(repo, report):
    lines = [
        "---", "tags:", "- time-series-forecasting", "- simons", "- safetensors",
        "datasets:", "- abel-lab/Simons-Pretrain", "---", "",
        "# BrightWise-100M", "",
        "An independent 100,082,976-parameter probabilistic time-series forecasting model. "
        "Trained from scratch with the Abel AI Lab Simons implementation, 12 layers, width 768, "
        "12 heads, patch length 32, up to 32,768 historical steps and 9 forecast quantiles.",
        "", "[Source and recipe](https://github.com/YimingWangMingle/Chaozhi-Brightwise-FM) · "
        "[Simons](https://github.com/Abel-ai-lab/Simons) · [Data attribution](SOURCES.md)", "",
        "## Inference", "", "Install the repository requirements and run from the code repository "
        "with `PYTHONPATH=vendor/simons/src`.", "", "```python", "import torch",
        "from simons import Simons", f'model = Simons.from_pretrained("{repo}", device="cpu")',
        "x = torch.sin(torch.arange(2048)[None, :] * (2 * torch.pi / 144))",
        "q = model.forecast(x, horizon=96)", "median = q[0, :, 4]", "```", "",
        "## Training and scope", "",
        "One A100, five training segments, 94,750 optimizer updates. Synthetic data precedes "
        "mixed training with a selected subset of Simons-Pretrain and four UCI sources. "
        "The release averages the final two checkpoints with equal weights. The Apache 2.0 "
        "license and notices for Simons code are included. Data sources retain their own terms.",
        "", "## Internal holdout results", "",
        "| UCI dataset | Windows | Horizon | Median MAE | Persistence MAE | Relative MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in report["datasets"].items():
        lines.append(f'| {k} | {r["series_windows"]} | {r["horizon"]} | {r["mae"]:.5g} | '
                     f'{r["persistence_mae"]:.5g} | {r["relative_mae"]:.4f} |')
    lines.extend(["", f'Macro relative MAE is {report["macro_relative_mae"]:.4f}. '
                  "Smaller values are better. The baseline repeats the last observation. "
                  "MAE is pooled across the selected target channels in each source. "
                  "These chronological or cycle holdouts share sources with training. "
                  "They do not establish zero-shot generalization to new domains or devices. "
                  "See evaluation.json for interval coverage and pinball loss. "
                  "Evaluate locally on your intended data and horizon before deployment.", ""])
    return "\n".join(lines)


def publish(folder, owner=None):
    report = validate(folder)
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import HfApi
    api = HfApi(endpoint="https://huggingface.co")
    user = api.whoami()["name"]
    require(user and (not owner or user == owner), "Unexpected logged-in Hugging Face account")
    repo = user + "/BrightWise-100M"
    receipt = folder/".publish.json"
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)
        for name in FILES:
            shutil.copyfile(folder/name, output/name)
        (output/"README.md").write_text(card(repo, report))
        require(validate(output) == report, "Release changed during staging")
        if not receipt.exists():
            api.create_repo(repo_id=repo, private=False, repo_type="model", exist_ok=False)
            receipt.write_text(json.dumps({"repo": repo, "weights": report["weights_sha256"]}))
        saved = json.loads(receipt.read_text())
        require(saved["repo"] == repo and saved["weights"] == report["weights_sha256"],
                "Release destination changed")
        info = api.model_info(repo, files_metadata=True)
        require(not info.private, "Unexpected private target")
        existing = {item.rfilename for item in info.siblings} - {".gitattributes"}
        expected = set(FILES) | {"README.md"}
        if not existing:
            api.upload_folder(repo_id=repo, folder_path=tmp, allow_patterns=sorted(expected),
                              parent_commit=info.sha, commit_message="Release accepted BrightWise-100M")
        info = api.model_info(repo, files_metadata=True, token=False)
        remote = {f.rfilename: f for f in info.siblings}
        require(not info.private and expected == set(remote)-{".gitattributes"}, "Verify remote file set")
        for name in expected:
            f = remote[name]
            p = output/name
            require(f.size == p.stat().st_size, f"Unexpected size for {name}")
            if f.lfs:
                require(f.lfs.sha256 == sha(p), f"Unexpected LFS content for {name}")
            else:
                require(f.blob_id == hashlib.sha1(b"blob %d\0" % f.size + p.read_bytes()).hexdigest(),
                        f"Unexpected Git content for {name}")
    receipt.write_text(json.dumps({**saved, "commit": info.sha, "public": True}))
    print("https://huggingface.co/" + repo, info.sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("owner", nargs="?", help="Optional expected personal account")
    parser.add_argument("--check", action="store_true", help="Local verification only")
    args = parser.parse_args()
    if args.check:
        print("Eligible", validate(args.folder)["weights_sha256"])
    else:
        publish(args.folder, args.owner)

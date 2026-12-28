"""Single-GPU Simons training controller with durable progress and bounded recovery."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = Path("runs")
PLAN = (("1", 20240), ("1-ext", 36000), ("2", 6000), ("3", 55000), ("4", 55000))
PY = sys.executable

def dump(path, x):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(x, indent=2, ensure_ascii=False))
    temp.replace(path)

def status(stage, **details):
    s = {"stage":stage, "updated_utc":time.strftime("%FT%TZ", time.gmtime()), **details}
    dump(ROOT / "status.json", s)
    print(json.dumps(s), flush=True)

def execute(*args):
    subprocess.run(list(map(str,args)), check=True, pass_fds=(9,))

def simons(*args):
    execute(PY,"-B","-m","simons.training",*args)

def train(name, goal, previous):
    config = CODE / "configs" / ("stage"+name+".yaml")
    key = hashlib.sha256(config.read_bytes()).hexdigest()
    parent = ROOT / ("stage"+name)
    parent.mkdir(parents=True, exist_ok=True)
    identity = parent/"recipe.sha256"
    if identity.exists() and identity.read_text()!=key:
        raise RuntimeError(f"Configuration changed during run {name}")
    identity.write_text(key)
    if name in ("3","4"):
        execute(PY, CODE/"brightwise"/"prepare.py","--check")
    for attempt in range(3):
        runs=sorted(parent.glob("try-*"))
        latest=next((r/"checkpoint.pt" for r in reversed(runs) if (r/"checkpoint.pt").exists()),None)
        first=0
        if latest:
            import torch
            state=torch.load(latest,map_location="meta",weights_only=True,mmap=True)
            first=int(state["step"])
            if first==goal:
                status(name, complete=True, step=goal, checkpoint=str(latest))
                return latest
            if first>goal:
                raise ValueError("Unexpected step number")
        dest=parent/f"try-{len(runs):03d}"
        args=["train","--config",config,"--output",dest]
        if previous: args.extend(["--warm-start",previous])
        if latest: args.extend(["--resume",latest])
        if name=="1": args.extend(["--max-steps",str(goal-first)])
        if name in ("3","4"):
            args.extend(["--data","data/univariate","--covariate-data","data/covariates"])
        status(name, directory=str(dest), stop_step=goal, resume=str(latest) if latest else None,
               previous=str(previous) if previous else None)
        try:
            simons(*args)
        except subprocess.CalledProcessError as e:
            if attempt==2 or e.returncode in (-2,-15,130,143): raise
            status(name, retry=attempt+1, exit_code=e.returncode)
            time.sleep(45)
            continue
        result=json.loads((dest/"run.json").read_text())
        expected=92995872 if name.startswith("1") else 100082976
        if result["steps"]!=goal or result["parameters"]!=expected:
            raise RuntimeError(f"Unexpected model/step count for {name}")
        status(name, complete=True, step=goal, checkpoint=str(dest/"checkpoint.pt"))
        return dest/"checkpoint.pt"
    raise RuntimeError("Retries exhausted")

def run():
    before=None
    outputs={}
    for stage,goal in PLAN:
        before=train(stage,goal,before)
        outputs[stage]=before
    status("export")
    folder=Path("artifacts/BrightWise-100M")
    soup=ROOT/"blended"/"checkpoint.pt"
    if not soup.exists():
        soup.parent.mkdir(exist_ok=True)
        simons("soup","--wise","0.5","--output",soup,outputs["3"],outputs["4"])
    if not (folder/"model.safetensors").exists():
        simons("export","--checkpoint",soup,"--output",folder)
    status("acceptance")
    execute(PY,CODE/"brightwise"/"evaluate.py","--model",folder)
    status("accepted", release_dir=str(folder))
    if os.environ.get("BW_HF_OWNER"):
        execute(PY,CODE/"brightwise"/"publish.py",folder,os.environ["BW_HF_OWNER"])
        status("published", repository=os.environ["BW_HF_OWNER"]+"/BrightWise-100M")

if __name__=="__main__":
    try:
        run()
    except BaseException as e:
        record=ROOT/"status.json"
        last=json.loads(record.read_text()) if record.exists() else {}
        status("stopped", error=type(e).__name__,previous_status=last.get("stage"))
        raise

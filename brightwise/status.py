"""Read-only progress, last recorded loss and local speed. Run in BW_ROOT."""
from collections import deque
from pathlib import Path
import json
import time

from pipeline import PLAN

OFFSETS = {"1":0, "1-ext":20240, "2":0, "3":8250, "4":49000}


def progress(root):
    status = json.loads((root/"status.json").read_text())
    name = status.get("stage")
    if name not in OFFSETS or "directory" not in status:
        return status
    directory = Path(status["directory"])
    record = directory/"training.jsonl"
    if not record.is_file():
        return status
    last = deque(maxlen=11)
    with record.open() as f:
        for line in f:
            if line.endswith("\n"):
                last.append(json.loads(line))
    if not last:
        return status
    start, end = last[0], last[-1]
    step = end["step"]
    done, total = 0, 0
    for stage, goal in PLAN:
        n = goal - OFFSETS[stage]
        if stage == name:
            done = total + step - OFFSETS[stage]
        total += n
    status.update(step=step, total_updates_done=done, total_updates_planned=total, loss=end["loss"],
                  log_age_s=round(time.time() - record.stat().st_mtime))
    if step > start["step"]:
        pace = (end["seconds"]-start["seconds"])/(step-start["step"])
        status.update(seconds_per_step=round(pace, 3),
                      hours_to_segment_end_at_current_speed=round((status["stop_step"]-step)*pace/3600, 2))
    return status


if __name__ == "__main__":
    print(json.dumps(progress(Path("runs")), indent=2, ensure_ascii=False))

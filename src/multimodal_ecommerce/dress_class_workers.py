"""Schedule the frozen inference worker with a host-dependent process count."""

import subprocess
import sys
import time

from multimodal_ecommerce.dress_class_inference import run_workers, validate_task, verify
from multimodal_ecommerce.dress_inference import atomic_json


def run_on_host(root, split, arm, workers, start=0, stop=None):
    from module3_grounded_prompt import exclusive

    if workers == 2:
        return run_workers(root, split, arm, start, stop)
    if workers != 3:
        raise ValueError("Choose two processes, or three on a host with sufficient RAM")
    spec = verify(root)
    validate_task(root, spec, split, arm)
    started = time.time()
    children, logs = [], []
    with exclusive(root / "locks/forward"):
        try:
            for shard in range(workers):
                log = (root / f"worker_{split}_{arm}_host3_{shard}.log").open("a", encoding="utf-8")
                logs.append(log)
                cmd = [sys.executable, "scripts/module3_dress_class.py", "worker",
                       "--output", str(root), "--split", split, "--arm", arm,
                       "--workers", str(workers), "--shard", str(shard), "--start", str(start)]
                if stop is not None:
                    cmd.extend(("--stop", str(stop)))
                children.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
            while any(c.poll() is None for c in children):
                if any(c.poll() not in (None, 0) for c in children):
                    raise RuntimeError(f"Forward worker failed for {split}/{arm}")
                time.sleep(1)
            if any(c.returncode for c in children):
                raise RuntimeError(f"Forward worker failed for {split}/{arm}")
        finally:
            for c in children:
                if c.poll() is None:
                    c.terminate()
            for c in children:
                c.wait()
            for log in logs:
                log.close()
    atomic_json(root / f"batch_{split}_{arm}.json", dict(
        workers=workers, start=start, stop=stop, observed_seconds=time.time()-started))

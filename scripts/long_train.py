"""Long detector trainings on Kaggle that survive the 12-hour session limit (automatic resume from Hugging Face).

    HF_TOKEN_UP=... python scripts/long_train.py --variant B_l300 --jobs jobs.json --data /kaggle/working/data --work /kaggle/working

jobs.json is a list of jobs; every job owns its GPU(s) and runs in parallel with the others:
    {"name": "EO", "kind": "panel", "modalities": ["EO"], "model": "yolo26l-obb.pt", "epochs": 100, "imgsz": 1280, "batch": 8,
     "device": "0", "extra": ["hsv_v=0.7", "freeze=10"], "infer": [["EO", 1600]]}
    {"name": "joint", "kind": "onestage", "modalities": ["EO", "IR"], "model": "yolo26m-obb.pt", "epochs": 300, "imgsz": 1280,
     "batch": 8, "device": "0,1", "crop": true, "infer": [[["EO", "IR"], 1280]]}
kind "panel": one-class module detector (scripts/train_detector.py, scheme full, the stage-1 recipe);
kind "onestage": 3-class detector on whole images (scripts/onestage3.py, the crack detector "B" recipe).

State lives in the HF model repo under longrun/<variant>/<job>/: last.pt and results.csv are pushed every 30 minutes, done.txt
when the training finished, dets_*.json after test inference. Running the same notebook again (any Kaggle account) resumes
every unfinished job from its last.pt and skips finished ones. Before --time-limit hours the run is stopped cleanly so the
newest checkpoint is on HF. A fresh run that dies of CUDA out-of-memory restarts with half the batch.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HF_REPO = os.environ.get("CKPT_REPO", "")   # Hugging Face model repo for checkpoints (set CKPT_REPO)
UPLOAD_EVERY = 1800


def train_cmd(job: dict, work: Path, resume: bool, batch: int) -> str:
    name = job["name"]
    if job["kind"] == "panel":
        mod = job["modalities"][0]
        base = (f"python scripts/train_detector.py --data-root {work}/yolo --modality {mod} --scheme full "
                f"--project {work}/runs --name {name}")
        if resume:
            return base + " --resume"
        extra = (" --set " + " ".join(job["extra"])) if job.get("extra") else ""
        return (base + f" --model {job['model']} --imgsz {job['imgsz']} --epochs {job['epochs']} --batch {batch} "
                f"--device {job['device']} --patience {job['epochs']} --save-period -1" + extra)
    base = f"python scripts/onestage3.py train --dataset {work}/ds_{name} --project {work}/runs --name {name}"
    if resume:
        return base + " --resume"
    extra = (" --set " + " ".join(job["extra"])) if job.get("extra") else ""
    return (base + f" --model {job['model']} --epochs {job['epochs']} --imgsz {job['imgsz']} --batch {batch} "
            f"--device {job['device']}" + extra)


def predict_cmds(job: dict, work: Path, data: Path) -> list[tuple[str, str]]:
    """(command, output json name) per inference setting; panel models predict each modality at its own size."""
    w = work / "runs" / job["name"] / "weights" / "last.pt"
    gpu = str(job["device"]).split(",")[0]
    out = []
    for mods, imgsz in job["infer"]:
        mods = [mods] if isinstance(mods, str) else list(mods)
        tag = "_".join(mods)
        crop = " --crop" if job.get("crop") else ""
        out.append((f"python scripts/onestage3.py predict --weights {w} --data {data} --modalities {' '.join(mods)} --imgsz {imgsz}"
                    f" --conf {job.get('conf', 0.01)}{crop} {job.get('predict_flags', '')} --device {gpu} --out {work}/out/dets_{job['name']}_{tag}.json",
                    f"dets_{tag}.json"))
    return out


def epochs_done(results_csv: Path) -> int:
    if not results_csv.exists():
        return 0
    return max(0, sum(1 for line in results_csv.read_text().splitlines() if line.strip()) - 1)


class Hub:
    def __init__(self, variant: str, token: str | None, dry: bool = False, local: str | None = None):
        self.variant, self.token, self.dry, self.local = variant, token, dry, Path(local) if local else None
        if not dry and not local:
            from huggingface_hub import HfApi
            self.api = HfApi(token=token)

    def path(self, job: str, f: str) -> str:
        return f"longrun/{self.variant}/{job}/{f}"

    def get(self, job: str, f: str, dest: Path) -> bool:
        if self.dry:
            return False
        if self.local:                                    # tests: a local folder stands in for the HF repo
            src = self.local / self.path(job, f)
            if not src.exists():
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            return True
        from huggingface_hub import hf_hub_download
        try:
            p = hf_hub_download(HF_REPO, self.path(job, f), token=self.token, local_dir=str(dest.parent / "_hf"))
        except Exception:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        return True

    def put(self, src: Path, job: str, f: str) -> None:
        if self.dry or not src.exists():
            return
        if self.local:
            dst = self.local / self.path(job, f)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            return
        try:
            self.api.upload_file(path_or_fileobj=str(src), path_in_repo=self.path(job, f), repo_id=HF_REPO, repo_type="model")
        except Exception as e:  # noqa: BLE001 - never let an upload hiccup kill a 10-hour training
            print(f"[{job}] upload {f} failed: {type(e).__name__}: {str(e)[:150]}", flush=True)


def safe_copy_ckpt(src: Path, dst: Path) -> bool:
    """Copy a checkpoint that ultralytics may be rewriting right now; keep it only if it loads."""
    if not src.exists():
        return False
    try:
        shutil.copyfile(src, dst)
        import torch
        torch.load(dst, map_location="cpu", weights_only=False)
        return True
    except Exception:
        return False


def retarget_checkpoint(ckpt: Path, run: Path) -> None:
    """Ultralytics resumes into the save_dir stored in the checkpoint. A checkpoint made on another machine
    points at a path that does not exist here (e.g. another volume id), so the resumed run would write its checkpoints and
    results.csv somewhere this runner never looks. Point it at the local run directory."""
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ta = ck.get("train_args") or {}
    if ta.get("save_dir") != str(run):
        ta.update(save_dir=str(run), project=str(run.parent), name=run.name)
        ck["train_args"] = ta
        torch.save(ck, ckpt)
        print(f"[{run.name}] checkpoint save_dir retargeted to {run}", flush=True)


def push_state(hub: Hub, job: dict, run: Path) -> None:
    tmp = run / "_upload_last.pt"
    if safe_copy_ckpt(run / "weights" / "last.pt", tmp):
        hub.put(tmp, job["name"], "last.pt")
    hub.put(run / "results.csv", job["name"], "results.csv")


def run_job(job: dict, a, hub: Hub, t_start: float, status: dict) -> None:
    name, work = job["name"], Path(a.work)
    run = work / "runs" / name
    log = work / "logs" / f"train_{name}.log"
    if hub.get(name, "done.txt", work / "state" / name / "done.txt"):
        print(f"[{name}] already finished on HF", flush=True)
        hub.get(name, "last.pt", run / "weights" / "last.pt")
        status[name] = "done"
        return
    if time.time() - t_start > a.time_limit * 3600 * 0.97:     # sequential mode: no time left for this job in this session
        status[name] = "paused"
        return
    resume = hub.get(name, "last.pt", run / "weights" / "last.pt")
    if resume:
        hub.get(name, "results.csv", run / "results.csv")
        retarget_checkpoint(run / "weights" / "last.pt", run)
        print(f"[{name}] resuming after {epochs_done(run / 'results.csv')} epochs", flush=True)
    batch = job["batch"]
    while True:
        cmd = train_cmd(job, work, resume, batch)
        print(f"[{name}] $ {cmd}", flush=True)
        with open(log, "a") as fh:
            p = subprocess.Popen(cmd, shell=True, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        last_up, killed = time.time(), False
        while p.poll() is None:
            time.sleep(a.poll)
            if time.time() - last_up > a.upload_every:
                last_up = time.time()
                push_state(hub, job, run)
                print(f"[{name}] {(time.time() - t_start) / 3600:5.2f} h  epoch {epochs_done(run / 'results.csv')}/{job['epochs']}",
                      flush=True)
            if time.time() - t_start > a.time_limit * 3600:
                push_state(hub, job, run)
                if hasattr(os, "killpg"):
                    os.killpg(p.pid, signal.SIGTERM)          # the whole process group (DDP workers included)
                else:
                    subprocess.call(f"taskkill /F /T /PID {p.pid}", shell=True)
                killed = True
                p.wait()
                print(f"[{name}] stopped at the time limit after {epochs_done(run / 'results.csv')} epochs; run the notebook "
                      f"again to resume", flush=True)
                break
        if killed:
            status[name] = "paused"
            return
        text = log.read_text(errors="ignore")[-20000:]
        if p.returncode != 0 and "OutOfMemoryError" in text and not resume and batch > 1:
            batch //= 2
            shutil.rmtree(run, ignore_errors=True)
            print(f"[{name}] CUDA out of memory -> retry with batch {batch}", flush=True)
            continue
        break
    push_state(hub, job, run)
    if p.returncode == 0 and epochs_done(run / "results.csv") >= job["epochs"] - 1:
        (work / "state").mkdir(exist_ok=True)
        done = work / "state" / f"{name}_done.txt"
        done.write_text(f"finished {epochs_done(run / 'results.csv')} epochs\n")
        hub.put(done, name, "done.txt")
        hub.put(run / "weights" / "best.pt", name, "best.pt")
        status[name] = "done"
    else:
        status[name] = f"failed (exit {p.returncode})"
        print("\n".join(log.read_text(errors="ignore").splitlines()[-25:]), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--time-limit", type=float, default=10.8, help="hours after which training is stopped and saved")
    ap.add_argument("--sequential", action="store_true", help="run the jobs one after another instead of in parallel")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only (no HF, no training)")
    ap.add_argument("--upload-every", type=float, default=UPLOAD_EVERY, help="seconds between checkpoint pushes")
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--local-state", help="tests: keep the state in this folder instead of the HF repo")
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs).read_text())
    work, data = Path(a.work), Path(a.data)
    for d in ("logs", "out", "runs", "state"):
        (work / d).mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        for j in jobs:
            print(train_cmd(j, work, False, j["batch"]))
            print(train_cmd(j, work, True, j["batch"]))
            for c, _ in predict_cmds(j, work, data):
                print(c)
        return 0
    hub = Hub(a.variant, os.environ.get("HF_TOKEN_UP"), local=a.local_state)
    # datasets
    if any(j["kind"] == "panel" for j in jobs) and not (work / "yolo").exists():
        subprocess.run(f"python scripts/prepare_yolo.py --data {data} --out {work}/yolo > {work}/logs/prepare_yolo.log 2>&1",
                       shell=True, cwd=REPO, check=True)
    for j in jobs:
        if j["kind"] == "onestage" and not (work / f"ds_{j['name']}").exists():
            crop = " --crop" if j.get("crop") else ""
            subprocess.run(f"python scripts/onestage3.py prepare --data {data} --out {work}/ds_{j['name']} "
                           f"--modalities {' '.join(j['modalities'])}{crop} {j.get('prepare_flags', '')} "
                           f"> {work}/logs/prepare_{j['name']}.log 2>&1", shell=True, cwd=REPO, check=True)
    status: dict = {}
    t_start = time.time()                                # the time limit counts training only (not dataset preparation)
    if a.sequential:                                      # one GPU shared by all jobs (e.g. a single A100): one after another
        for j in jobs:
            run_job(j, a, hub, t_start, status)
    else:
        ts = [threading.Thread(target=run_job, args=(j, a, hub, t_start, status)) for j in jobs]
        for t in ts:
            t.start()
            time.sleep(30)
        for t in ts:
            t.join()
    print("training status:", status, flush=True)
    # inference for finished jobs (dets with conf >= 0.01, original image coordinates)
    for j in jobs:
        if status.get(j["name"]) != "done":
            continue
        for cmd, fname in predict_cmds(j, work, data):
            out = Path(cmd.split("--out ")[1])
            if hub.get(j["name"], fname, work / "state" / j["name"] / fname):
                print(f"[{j['name']}] {fname} already on HF", flush=True)
                continue
            rc = subprocess.call(f"{cmd} > {work}/logs/predict_{j['name']}_{fname}.log 2>&1", shell=True, cwd=REPO)
            print(f"[{j['name']}] predict {fname} exit {rc}", flush=True)
            print(Path(f"{work}/logs/predict_{j['name']}_{fname}.log").read_text(errors="ignore")[-600:], flush=True)
            hub.put(out, j["name"], fname)
    for f in (work / "logs").glob("*.log"):
        hub.put(f, "logs", f.name)
    print("FINAL STATUS:", status, "(run the notebook again if anything is 'paused')", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

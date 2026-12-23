#!/usr/bin/env python3
"""Run a list of experiments from a JSON config with one log file per run, one run per GPU at a time.

    python bin/run_experiments.py configs/final_part_a.json --out outputs/final_a --data_dir data

With two GPUs (Kaggle "GPU T4 x2") two runs go side by side, which halves the quota used; --workers 1 forces one.
A run that reads the tuning of another run in the same config (TUNED/<run>/...) waits for it. A failing run is
logged and the others still run. Any other arguments are appended to every run (e.g. `--quick` for a smoke test).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def count_gpus():
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        return sum(line.startswith("GPU") for line in r.stdout.splitlines())
    except FileNotFoundError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--volumes", default=None, help="folder with 3D volumes; replaces VOLUMES in the config")
    ap.add_argument("--only", nargs="*", help="run only these run names")
    ap.add_argument("--workers", type=int, default=None, help="runs side by side (default: number of GPUs, at least 1)")
    ap.add_argument("--budget_hours", type=float, default=None,
                    help="skip a run if it would not finish within this many hours (uses each run's est_min)")
    ap.add_argument("--zip", default=None, help="after every run, write all results so far to this .zip")
    ap.add_argument("--tuned_dir", default=None,
                    help="folder with the tuning runs of an earlier session; replaces TUNED (default: this --out)")
    a, extra = ap.parse_known_args()          # anything unknown (e.g. --quick) is passed on to every run
    extra = [x for x in extra if x != "--"]
    with open(a.config) as f:
        cfg = json.load(f)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    gpus = count_gpus()
    # the GPUs we were given (a cluster may assign 2,3 of 8), else all of them
    devices = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x] or [str(i) for i in range(gpus)]
    gpus = len(devices) if gpus else 0
    workers = a.workers or max(gpus, 1)
    status, lock, t_start = {}, threading.Lock(), time.time()
    todo = [r for r in cfg["runs"] if not a.only or r["name"] in a.only]
    names = {r["name"] for r in todo}
    needs = {r["name"]: {m for x in r["args"] for m in re.findall(r"TUNED/([^/]+)/", x)} & names - {r["name"]}
             for r in todo}
    if a.tuned_dir:
        needs = {n: set() for n in needs}
    print(f"{len(todo)} runs, {gpus} GPU(s), {workers} side by side", flush=True)

    def save():
        with open(os.path.join(a.out, "status.json"), "w") as f:
            json.dump(status, f, indent=1)

    def skip(name, why):
        print(f"===> {name}: SKIPPED ({why})", flush=True)
        status[name] = {"ok": False, "skipped": why}
        save()

    def take():
        """Next run that can start now; None if some still wait for a tuning run; False if nothing is left."""
        with lock:
            for run in list(todo):
                name = run["name"]
                bad = [n for n in needs[name] if n in status and not status[n]["ok"]]
                if bad:
                    todo.remove(run)
                    skip(name, f"needs {', '.join(bad)}, which did not finish")
                    continue
                if any(n not in status for n in needs[name]):
                    continue
                todo.remove(run)
                if a.budget_hours and "--quick" not in extra:
                    used = (time.time() - t_start) / 60
                    need = run.get("est_min", 0) * 1.15                 # 15% safety margin on the estimate
                    if used + need > a.budget_hours * 60:
                        skip(name, f"time budget: {used:.0f} min used, needs ~{need:.0f} min")
                        continue
                if "VOLUMES" in run["args"] and not a.volumes:
                    skip(name, "needs --volumes")
                    continue
                return run
            return None if todo else False

    def execute(run, w):
        name = run["name"]
        args = [a.volumes if x == "VOLUMES" else x for x in run["args"]]
        args = [x.replace("OUTDIR", a.out) for x in args]    # OUTDIR = this session's output folder
        args = [x.replace("TUNED", a.tuned_dir or a.out) for x in args]   # TUNED = where the tuning runs are
        cmd = [sys.executable, os.path.join(HERE, "thesis-gs")] + args + \
              ["--data_dir", a.data_dir, "--out", os.path.join(a.out, name)] + extra
        log_path = os.path.join(a.out, "logs", f"{name}.log")
        print(f"\n===== {name} (worker {w}): {' '.join(args)}", flush=True)
        env = dict(os.environ)
        if gpus > 1:
            env["CUDA_VISIBLE_DEVICES"] = devices[w % len(devices)]
        t0 = time.time()
        tag = f"[{name}] " if workers > 1 else ""
        with open(log_path, "w") as logf:
            logf.write(" ".join(cmd) + "\n\n")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in p.stdout:
                print(tag + line, end="", flush=True)
                logf.write(line)
                logf.flush()
            p.wait()
            logf.write(f"\nEXIT CODE {p.returncode}\n")
        with lock:
            status[name] = {"ok": p.returncode == 0, "minutes": round((time.time() - t0) / 60, 1)}
            print(f"===> {name}: {'OK' if p.returncode == 0 else 'FAILED, see ' + log_path}", flush=True)
            save()
            if a.zip:                                               # partial results survive a time-out
                base = a.zip[:-4] if a.zip.endswith(".zip") else a.zip
                shutil.make_archive(base + "_tmp", "zip", a.out)
                os.replace(base + "_tmp.zip", base + ".zip")

    def worker(w):
        while True:
            run = take()
            if run is False:
                return
            if run is None:
                time.sleep(1)
                continue
            try:
                execute(run, w)
            except Exception as e:                                  # never leave a dependent run waiting
                with lock:
                    print(f"===> {run['name']}: FAILED ({e})", flush=True)
                    status.setdefault(run["name"], {"ok": False, "error": str(e)})
                    save()

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    save()
    print("\nSummary:", json.dumps(status, indent=1))


if __name__ == "__main__":
    main()

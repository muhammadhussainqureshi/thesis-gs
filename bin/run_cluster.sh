#!/bin/bash
#SBATCH --job-name=gauss-icml
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=gauss-icml-%j.log
# (Edit the lines above for your cluster: add --account / --partition / --qos, more GPUs, another --time.)
#
# Gaussian representations for physical inverse problems: all experiments in one script.
# Author: Muhammad Hussain Qureshi (ITU), advisor Dr. Ali Murtaza.
# Code: https://github.com/muhammadhussainqureshi/thesis-gs (branch icml-revisions)
#
# USAGE   bash run_cluster.sh <part>                                     GPU-hours on one T4 (estimates)
#   setup        install + download data, no GPU (use a node with internet)
#   check        every kind of run with tiny settings, to see that all works       minutes
#   fractional   fractional-order memory on 21, 81 and 161 frames                  about 141  (+ 17 it depends on)
#   operator     neural operators trained on 2,000 flows                           about 150
#   cells        the remaining 3D cell experiments                                 about 70
#   flow         the remaining per-flow experiments                                about 86
#   all          everything above
#   <session>    one session only, e.g. icml3_10_op_first (names: configs/icml2_*.json, icml3_*.json)
#   Several parts can be given at once. With SLURM: run "setup" on the login node, then  sbatch run_cluster.sh check
#
# - Please run "check" first. Short on GPUs? Start with:  icml3_10_op_first icml3_01_frac_tune icml3_03_long81
# - Uses every GPU it is given, one run per GPU. To limit it: CUDA_VISIBLE_DEVICES=0,1 bash run_cluster.sh ...
# - Runs that a part depends on (weight tuning) are added by themselves.
# - Stopped or timed out? Start the same command again: finished runs are skipped, operators continue from their
#   checkpoint, other runs restart (the longest takes about 7 hours on a T4).
# - Send back: thesis_gs_run/results_<part>.zip
# - Needs: Python 3.10+, git, an NVIDIA GPU with 16 GB, about 25 GB of disk. Everything is written to
#   ./thesis_gs_run (change: WORK=/path). The code is fetched once; UPDATE=1 fetches the newest version.
# - "PyTorch sees no GPU" with an older NVIDIA driver: delete thesis_gs_run/venv and run setup again with
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 in front of the command.
set -euo pipefail

PARTS=("${@:-check}")
MODE="$(IFS=+; echo "${PARTS[*]}")"
[ "$MODE" = check ] && QUICK=1
WORK="${WORK:-$PWD/thesis_gs_run}"
PYTHON="${PYTHON:-python3}"
mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"
CODE="$WORK/code"; IB="$WORK/InverseBench"; DATA="$WORK/data"; VOL="$WORK/volumes"; OUT="$WORK/out"
mkdir -p "$DATA" "$VOL" "$OUT"

# ---------- 1. Code and Python environment ----------
[ -d "$CODE/.git" ] || git clone -q -b icml-revisions https://github.com/muhammadhussainqureshi/thesis-gs "$CODE"
[ "${UPDATE:-0}" = 1 ] && git -C "$CODE" pull -q --ff-only
[ -d "$IB/inverse_problems" ] || git clone -q --depth 1 https://github.com/devzhk/InverseBench.git "$IB"
if [ ! -f "$WORK/venv/.ready" ]; then
  "$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 or newer is needed (set PYTHON=...)"'
  "$PYTHON" -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install -q --upgrade pip
  # Same PyTorch as all earlier results: with 2.16 the 3D Gaussian fits came out about 0.5 dB lower (tested Dec 22, 2026)
  "$WORK/venv/bin/pip" install -q torch==2.11.0 ${TORCH_INDEX:+--index-url "$TORCH_INDEX"}
  "$WORK/venv/bin/pip" install -q -r "$CODE/requirements.txt" tabulate
  touch "$WORK/venv/.ready"
fi
PY="$WORK/venv/bin/python"

# ---------- 2. Data (InverseBench Navier-Stokes test set and training set, BBBC024 cell volumes) ----------
fetch() {  # fetch <url> <file> <where to get it by hand>
  [ -s "$2" ] && return 0
  echo "Downloading $(basename "$2") ..."
  if ! "$PY" - "$1" "$2.part" <<'PYEOF'
import shutil, sys, zipfile, requests
with requests.get(sys.argv[1], headers={"User-Agent": "Mozilla/5.0"}, stream=True, timeout=300) as r:
    r.raise_for_status()
    with open(sys.argv[2], "wb") as f:
        shutil.copyfileobj(r.raw, f)
assert zipfile.is_zipfile(sys.argv[2]), "the download is not a zip file"
PYEOF
  then echo "Download failed. Please get it from $3 and save it as $2"; exit 1; fi
  mv "$2.part" "$2"
}
fetch "https://data.caltech.edu/records/zg89b-mpv16/files/navier-stokes-test.zip?download=1" \
      "$DATA/navier-stokes-test.zip" "https://data.caltech.edu/records/zg89b-mpv16"
fetch "https://data.caltech.edu/records/zg89b-mpv16/files/navier-stokes-train.zip?download=1" \
      "$DATA/navier-stokes-train.zip" "https://data.caltech.edu/records/zg89b-mpv16"
B=BBBC024_v1_c00_highSNR_foreground.zip
fetch "https://data.broadinstitute.org/bbbc/BBBC024/$B" "$DATA/$B" "https://bbbc.broadinstitute.org/BBBC024"
if [ ! -f "$VOL/.ready" ]; then
  "$PY" -m zipfile -e "$DATA/$B" "$VOL"; touch "$VOL/.ready"
fi
if [ "$MODE" = setup ]; then echo "Setup finished. Next: run this script with 'check' on a GPU node."; exit 0; fi

# ---------- 3. GPUs ----------
GPUS="$("$PY" - <<'PYEOF'
import os, torch
n = torch.cuda.device_count() if torch.cuda.is_available() else 0
v = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x]
print(",".join(v[:n] if v else map(str, range(n))))
PYEOF
)"
if [ -z "$GPUS" ] && [ "${CPU:-0}" != 1 ]; then echo "PyTorch sees no GPU here; run this on a GPU node."; exit 1; fi
export CUDA_VISIBLE_DEVICES="$GPUS" MPLBACKEND=Agg
[ "${QUICK:-0}" = 1 ] && OUT="$WORK/out_check" && mkdir -p "$OUT"
WORKERS="$(echo "$GPUS" | tr ',' '\n' | grep -c . || true)"; [ "$WORKERS" -gt 0 ] || WORKERS=1
echo "GPUs: ${GPUS:-none}"

# ---------- 4. Build the run list: chosen sessions merged, finished runs left out ----------
"$PY" - "$CODE" "$OUT" "$WORK" "$MODE" "${QUICK:-0}" <<'PYEOF'
import glob, json, os, re, sys
code, out, work, mode, quick = sys.argv[1:]
sessions = {os.path.basename(p)[:-5]: json.load(open(p))["runs"] for p in sorted(glob.glob(f"{code}/configs/icml[23]_*.json"))}
pick = lambda *pre: [s for s in sessions if s.startswith(pre)]
parts = {"fractional": [s for s in pick("icml3_") if "_op_" not in s], "operator": [s for s in pick("icml3_") if "_op_" in s],
         "cells": pick("icml2_06", "icml2_07", "icml2_10", "icml2_11"),
         "flow": pick("icml2_02", "icml2_03", "icml2_05", "icml2_08", "icml2_09")}
parts["all"] = parts["check"] = [s for k in ("operator", "fractional", "flow", "cells") for s in parts[k]]
every = {r["name"]: r for runs in sessions.values() for r in runs}
want = []
def add(r):                                   # the tuning a run reads comes before it
    for d in re.findall(r"TUNED/([^/]+)/", " ".join(r["args"])):
        add(every[d])
    if r["name"] not in {x["name"] for x in want}:
        want.append(r)
for m in mode.split("+"):
    if m not in parts and m not in sessions:
        sys.exit(f"Unknown part '{m}'. Parts: setup, {', '.join(parts)}; sessions: {', '.join(sessions)}")
    for s in parts.get(m, [m]):
        for r in sessions[s]:
            add(r)
if mode == "check":                           # one of each kind is enough
    seen, few = set(), []
    for r in want:
        a = r["args"]
        g = lambda k: a[a.index(k) + 1] if k in a else ""
        kind = (g("--task"), g("--deform"), g("--op_spatial"), g("--op_temporal"), g("--op_output"), g("--arms"),
                "--lambda_from" in a, "--freeze_geometry" in a, "--blur_sigma" in a, g("--gmamba"))
        if kind not in seen:
            seen.add(kind); few.append(r)
    want = []
    for r in few: add(r)
for r in want:                                # the time limit is for Kaggle; here the job's own limit counts
    if "--op_max_hours" in r["args"]:
        i = r["args"].index("--op_max_hours"); del r["args"][i:i + 2]
def finished(name):
    try:
        return open(f"{out}/logs/{name}.log").read().rstrip().endswith("EXIT CODE 0")
    except OSError:
        return False
todo = [r for r in want if not finished(r["name"])]
print(f"{len(want)} runs in '{mode}', {len(want) - len(todo)} already finished" + ("" if quick == "1" else
      f", about {sum(r.get('est_min', 0) for r in todo) / 60:.0f} T4 GPU-hours to go"))
json.dump({"runs": todo}, open(f"{work}/todo_{mode}.json", "w"), indent=1)
json.dump([r["name"] for r in want], open(f"{work}/names_{mode}.json", "w"))
PYEOF

# ---------- 5. Run ----------
EXTRA=(); [ "${QUICK:-0}" = 1 ] && EXTRA=(--quick --quick_iters "${QUICK_ITERS:-40}")
"$PY" "$CODE/bin/run_experiments.py" "$WORK/todo_$MODE.json" --out "$OUT" --data_dir "$DATA" --volumes "$VOL" \
      --workers "$WORKERS" --ib_dir "$IB" --local_dir "$WORK/lmdb" ${EXTRA[@]+"${EXTRA[@]}"}

# ---------- 6. Report and zip ----------
if [ "${QUICK:-0}" != 1 ]; then
  RUNS=(); for d in "$OUT"/*/; do [ "$(basename "$d")" = logs ] || RUNS+=("$d"); done
  for r in icml_report icml3_report; do
    "$PY" "$CODE/bin/$r.py" "${RUNS[@]}" --out "$WORK/report/$r" > /dev/null || echo "($r skipped; the raw results are in the zip)"
  done
fi
"$PY" - "$MODE" "$OUT" "$WORK" <<'PYEOF'
import json, os, subprocess, sys, zipfile
mode, out, work = sys.argv[1:]
names = json.load(open(f"{work}/names_{mode}.json"))
ok = lambda n: os.path.exists(f"{out}/logs/{n}.log") and open(f"{out}/logs/{n}.log").read().rstrip().endswith("EXIT CODE 0")
bad = [n for n in names if not ok(n)]
gpu = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout
with zipfile.ZipFile(f"{work}/results_{mode}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    commit = subprocess.run(["git", "-C", f"{work}/code", "log", "-1", "--oneline"], capture_output=True, text=True).stdout
    z.writestr("run_info.txt", f"part {mode}\n{commit}{gpu}\nnot finished: {bad}\n")
    for base, top in ((out, "out"), (f"{work}/report", "report")):
        for d, _, fs in os.walk(base):
            for f in fs:
                p = os.path.join(d, f)
                if f == "ckpt.pt.tmp" or f.startswith("sequences_n"):
                    continue
                z.write(p, os.path.join(top, os.path.relpath(p, base)))
print(f"\n{len(names) - len(bad)} of {len(names)} runs finished. Please send back: {work}/results_{mode}.zip")
if bad:
    print("Not finished:", ", ".join(bad), f"\nLogs: {out}/logs. Start the same command again to retry them.")
    sys.exit(1)
PYEOF

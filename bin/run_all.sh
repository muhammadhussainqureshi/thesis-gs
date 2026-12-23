#!/bin/bash
#SBATCH --job-name=icml
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=1-6%1
#SBATCH --output=icml_%A_%a.log
#
# ICML 2027 experiments, everything in one file. Muhammad Hussain Qureshi, supervisor Dr. Ali Murtaza (ITU).
#
# ON A GPU MACHINE, one command:         bash run_all.sh
#
# ON A SLURM CLUSTER, two commands:      bash run_all.sh setup      (login node: installs and downloads, no GPU)
#                                        sbatch run_all.sh          (add your --account / --partition above if needed)
#   The job repeats up to 6 times, one after the other, so a 24-hour limit is fine. Each one continues where the last
#   stopped, and the extra ones end at once when everything is done.
#
# It installs what it needs, tests itself, and runs all experiments on every GPU it is given. Nothing to confirm in
# between. If it stops for any reason, start the same command again: finished runs are skipped.
# When it says ALL DONE, please send back one file:  icml_all/results.zip   (it is also updated after every part).
#
# Needs: Linux, NVIDIA GPU(s) with 16 GB, Python 3.10+, git, about 60 GB of disk. No sudo.
# Time: about 365 GPU-hours on a T4, so about 4 days on four T4s, less on newer GPUs.
# Options: ROOT=/scratch/me/icml_all (where to work), PYTHON=/path/to/python3,
#          TORCH_INDEX=https://download.pytorch.org/whl/cu126 (only for an older NVIDIA driver).
set -uo pipefail
PIN="d91db228d60b1663463091d6ce44d329889c11fa"
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}/icml_all}"
mkdir -p "$ROOT" && ROOT="$(cd "$ROOT" && pwd)" || exit 1
SRC="$ROOT/source"; W1="$ROOT/icml_work"; W2="$ROOT/thesis_gs_run"
say() { printf '\n######## %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }
stop() { say "STOPPED: $*"; exit 1; }

get() {  # get <folder>: our code at one fixed version
  [ -d "$1/.git" ] || git clone -q -b icml-revisions https://github.com/muhammadhussainqureshi/thesis-gs "$1" || return 1
  [ "$(git -C "$1" rev-parse HEAD)" = "$PIN" ] || git -C "$1" checkout -q "$PIN"
}
first()  { WORK="$W1" bash "$SRC/bin/run_icml_experiments.sh" "$@" 2>&1 | sed -u 's/ *Please send back.*//'; }
second() { WORK="$W2" bash "$SRC/bin/run_cluster.sh" "$@" 2>&1 | sed -u 's/ *Please send back.*//'; }
collect() {
  "$W2/venv/bin/python" - "$ROOT" <<'PY'
import glob, os, sys, zipfile
root = sys.argv[1]
parts = [f for f in glob.glob(f"{root}/thesis_gs_run/results_*.zip") if not f.endswith("results_check.zip")]
files = [f"{root}/icml_work/icml_results.zip", f"{root}/problems.txt"] + sorted(parts, key=os.path.getmtime)[-1:]   # the newest holds all
with zipfile.ZipFile(f"{root}/results.zip.part", "w") as z:
    for f in files:
        if os.path.exists(f):
            z.write(f, os.path.basename(f))
os.replace(f"{root}/results.zip.part", f"{root}/results.zip")
PY
}

if [ ! -f "$ROOT/.setup_done" ] || [ "${1:-}" = setup ]; then
  [ -z "${TORCH_INDEX:-}" ] || rm -rf "$W1/venv" "$W2/venv"          # other PyTorch build: install again
  say "Setup: packages, code and data (needs internet, about 10 minutes)"
  if ! { get "$SRC" && mkdir -p "$W2" && get "$W2/code" && first setup && second setup; }; then
    stop "setup failed, see the message above. Without internet on the GPU node, run 'bash run_all.sh setup' on the login node."
  fi
  touch "$ROOT/.setup_done"
fi
if [ "${1:-}" = setup ]; then say "Setup finished. Next: sbatch run_all.sh"; exit 0; fi

: > "$ROOT/problems.txt"
say "Self-test (about 25 minutes the first time)"
first check  || stop "the self-test failed, see the lines above. For an old NVIDIA driver: TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash run_all.sh setup"
second check || stop "the self-test failed, see the lines above."
grep -q DIFFERENT "$W1/runs/check.txt" && { echo "self-test: numbers differ from ours, see check.txt" >> "$ROOT/problems.txt"
  echo "Some numbers differ from ours. We will look at that later; the experiments continue."; }

part() {  # part <first|second> <what...>: a failed part is noted and the next one still runs
  say "Experiments: ${*:2}"
  "$@" || echo "not complete: ${*:2}" >> "$ROOT/problems.txt"
  collect
}
part first 3d
part second icml3_10_op_first icml3_01_frac_tune icml3_03_long81
part second operator
part second fractional

if [ -s "$ROOT/problems.txt" ]; then
  say "FINISHED, with these notes:"; cat "$ROOT/problems.txt"
  echo "Starting the same command once more retries runs that did not finish. Either way, please send back $ROOT/results.zip"
  grep -q "not complete" "$ROOT/problems.txt" && exit 1
else
  say "ALL DONE. Please send back this one file: $ROOT/results.zip"
fi
exit 0

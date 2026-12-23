#!/usr/bin/env bash
# =====================================================================================================
#  ICML 2027 experiments: bounded Gaussians for physics inverse problems
#  Student: Muhammad Hussain Qureshi. Supervisor: Dr. Ali Murtaza (ITU).      Script version: Dec 22, 2026
# =====================================================================================================
#
#  WHAT TO RUN (in this order, from a folder with about 30 GB free)
#
#    1.  bash run_icml_experiments.sh setup     Installs everything and downloads the code and data.
#                                               Needs internet, no GPU. Fine on a login node.
#    2.  bash run_icml_experiments.sh check     About 20 minutes on one T4 GPU. Compares four short runs with our
#                                               own numbers and prints PASS or DIFFERENT for each.
#                                               Please send us the output before step 3.
#    3.  bash run_icml_experiments.sh 3d        Main job: 22 runs, about 57 GPU-hours on a T4.
#                                               Uses every GPU it is given, one run per GPU: about 15 hours
#                                               on four T4 GPUs, less on newer ones.
#
#  Then send back the file   icml_work/icml_results.zip   (tables, logs and a report; no model files).
#
#  IF IT STOPS (time limit, crash): run the same command again. Finished runs are skipped.
#  PROGRESS:  bash run_icml_experiments.sh status
#
#  NEEDS:  Linux, NVIDIA GPU with 16 GB, Python 3.10 or newer, git. No sudo.
#
#  SLURM example (change the account, partition and GPU syntax to yours; run "setup" on the login node first):
#    sbatch --job-name=icml --nodes=1 --gres=gpu:4 --cpus-per-task=16 --mem=64G --time=24:00:00 \
#           --output=icml_%j.log --wrap "bash run_icml_experiments.sh 3d"
#  Use one node per folder. Two jobs must not share the same icml_work folder at the same time.
#
#  SETTINGS (optional, put before the command, e.g.  WORK=/scratch/me/icml bash run_icml_experiments.sh setup )
#    WORK         folder for everything                         (default ./icml_work)
#    GPUS         GPUs to use, e.g. GPUS=0,1                    (default: all that are visible)
#    PYTHON       Python to use                                 (default python3)
#    TORCH_INDEX  PyTorch build for an older NVIDIA driver, e.g. https://download.pytorch.org/whl/cu126
#
#  OPTIONAL MODE, only if we ask for it:
#    bash run_icml_experiments.sh flow          Flow experiments, about 45 GPU-hours on a T4. Backup for our Kaggle runs.
# =====================================================================================================
set -euo pipefail

MODE="${1:-help}"
REPO="https://github.com/muhammadhussainqureshi/thesis-gs"
COMMIT="125f6cb86c4bad2593e3181fae9a6657943641d7"
WORK="${WORK:-$PWD/icml_work}"
PYTHON="${PYTHON:-python3}"
TORCH_VERSION="2.11.0"          # please do not change, see setup()
mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"
CODE="$WORK/thesis-gs"; VENV="$WORK/venv"; PY="$VENV/bin/python"
export WORK CODE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MPLBACKEND=Agg PYTHONUNBUFFERED=1

say()  { printf '\n== %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

write_helper() {
cat > "$WORK/helper.py" <<'PY'
import csv, fcntl, glob, json, os, re, shutil, subprocess, sys, threading, time, zipfile

WORK, CODE = os.environ["WORK"], os.environ["CODE"]
OUT, DATA, VOL = f"{WORK}/runs", f"{WORK}/data", f"{WORK}/data/bbbc024"
IB, LOCAL = f"{WORK}/InverseBench", f"{WORK}/data/unzipped"
EXTRA = os.environ.get("EXTRA_ARGS", "").split()          # for testing this script only
SESSIONS = {"3d": ["icml2_10_smooth", "icml2_11_frozen", "icml2_07_sweep_13455", "icml2_06_sweep_small"],
            "flow": ["icml2_02_flow_tune", "icml2_02b_transport_wide", "icml2_03_flow_final"]}

# Prior weights chosen on tuning volumes 0-1 in our Kaggle session icml2_01_tune3d: (method, l1, tv).
# Reusing them saves about 12 GPU-hours. The psnr column is a placeholder: there is one row per arm to choose from.
TUNED = {"tune_s34": [("grid", 0, 0), ("grid", .1, 0), ("grid", 0, .1), ("grid", .1, .03),
                      ("gaussians", 0, 0), ("gaussians", .1, 0), ("gaussians", 0, .1), ("gaussians", .1, .1)],
         "tune_s20": [("grid", 0, 0), ("grid", .1, 0), ("grid", 0, 1), ("grid", .3, 1),
                      ("gaussians", 0, 0), ("gaussians", .3, 0), ("gaussians", 0, 1), ("gaussians", .1, 1)]}

FLOW = ["--task", "ns4d", "--obs_ratios", "0.1", "--samples", "2", "--mlp_width", "175", "--val_frames", "8", "16",
        "--seeds", "0"]
CHECK = [
    {"name": "check_grid_transport", "est_min": 6,
     "args": FLOW + ["--deform", "grid", "--temporal_reg", "0", "--transport_reg", "0.3"]},
    {"name": "check_mlp_smooth", "est_min": 7, "args": FLOW + ["--deform", "mlp", "--temporal_reg", "0.3"]},
    {"name": "check_3d", "est_min": 15,
     "args": ["--task", "scatter3d", "--physics", "born3d", "--skip_direct", "--volumes", "VOLUMES", "--crop", "0.5",
              "--receivers", "60", "--noise_rel", "0.02", "--bounded", "--init_from_grid", "--samples", "1",
              "--vol_start", "2", "--tuned_from", "TUNED/tune_s34/scatter3d/results.csv", "--arms", "grid_tv",
              "gaussians_tv", "--n_final", "5500", "--grid_down", "1"]}]
# Test PSNR (dB) of the same runs on Kaggle T4 GPUs, Dec 21 and 22, 2026.
EXPECT = [("check_grid_transport", "ns4d", {}, "heldout_frames_psnr", [31.55, 31.38], "flow, pixel grid + transport"),
          ("check_mlp_smooth", "ns4d", {}, "heldout_frames_psnr", [24.15, 22.90], "flow, Gaussians + smoothness"),
          ("check_3d", "scatter3d", {"method": "grid_tv"}, "psnr", [28.77], "3D cells, voxel grid + TV"),
          ("check_3d", "scatter3d", {"method": "gaussians_tv"}, "psnr", [29.32], "3D cells, Gaussians + TV")]


def volumes():
    return [f for f in glob.glob(f"{VOL}/**/*", recursive=True) if f.lower().endswith((".ics", ".tif", ".npy"))]


def data():
    import requests
    sys.path.insert(0, f"{CODE}/src")
    from thesis_gs.utils import UA, ensure_inversebench, ensure_lmdb_dataset
    ensure_inversebench(IB)
    print("InverseBench code: ok")
    print("flow data:", ensure_lmdb_dataset("navier-stokes-test", DATA, LOCAL))
    if len(volumes()) < 12:
        name = "BBBC024_v1_c00_highSNR_foreground.zip"
        url, dst = f"https://data.broadinstitute.org/bbbc/BBBC024/{name}", f"{DATA}/{name}"
        if not os.path.exists(dst):
            print("downloading", url)
            with requests.get(url, headers=UA, stream=True, timeout=300) as r:
                if r.status_code != 200:
                    sys.exit(f"ERROR: download failed (HTTP {r.status_code}). Get {url} by hand and put it at {dst}")
                r.raw.decode_content = True
                with open(dst + ".part", "wb") as f:
                    shutil.copyfileobj(r.raw, f)
            os.replace(dst + ".part", dst)
        try:
            zipfile.ZipFile(dst).extractall(VOL)
        except zipfile.BadZipFile:
            os.remove(dst)
            sys.exit(f"ERROR: {name} was damaged and has been removed. Run setup again.")
    n = len(volumes())
    if n < 12:
        sys.exit(f"ERROR: only {n} cell volumes in {VOL}; at least 12 are needed.")
    print(f"3D cell data: {n} volumes")


def gpus():
    """GPU ids to use. Respects GPUS and the CUDA_VISIBLE_DEVICES that SLURM sets, so no one else's GPU is touched."""
    for v in ("GPUS", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(v) is not None:
            ids = [x.strip() for x in os.environ[v].split(",") if x.strip()]
            if ids:
                return ids
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        return [str(i) for i in range(sum(line.startswith("GPU") for line in r.stdout.splitlines()))]
    except FileNotFoundError:
        return []


def runs_of(mode):
    if mode == "check":
        return CHECK
    return [r for s in SESSIONS[mode] for r in json.load(open(f"{CODE}/configs/{s}.json"))["runs"]]


def done(name):
    return os.path.exists(f"{OUT}/{name}/DONE")


def write_tuned():
    for name, rows in TUNED.items():
        p = f"{OUT}/{name}/scatter3d/results.csv"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "l1", "tv", "down", "psnr"])
            w.writerows([m, l1, tv, 1, 0.0] for m, l1, tv in rows)


def run(mode):
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    lockf = open(f"{WORK}/.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("ERROR: another job is already using this icml_work folder.")
    write_tuned()
    ids = gpus()
    if not ids:
        if not os.environ.get("ALLOW_CPU"):
            sys.exit("ERROR: no GPU found. Run this step on a GPU node.")
        ids = [""]
    todo, failed, lock = [r for r in runs_of(mode) if not done(r["name"])], [], threading.Lock()
    total, finished = len(runs_of(mode)), len(runs_of(mode)) - len(todo)
    mine = {r["name"] for r in todo}
    needs = {r["name"]: {m for x in r["args"] for m in re.findall(r"TUNED/([^/]+)/", x)} & mine for r in todo}
    chain = {r["name"]: r["est_min"] for r in todo}            # own time + longest run that waits for it
    for r in todo:
        for n in needs[r["name"]]:
            chain[n] = max(chain[n], next(q["est_min"] for q in todo if q["name"] == n) + r["est_min"])
    todo.sort(key=lambda r: -chain[r["name"]])
    print(f"{mode}: {finished} of {total} runs already done, {len(todo)} to do on GPU(s) {', '.join(ids) or 'none (CPU)'}")

    def take():
        with lock:
            for r in list(todo):
                bad = needs[r["name"]] & set(failed)
                if bad:
                    todo.remove(r)
                    failed.append(r["name"])
                    print(f"SKIPPED {r['name']}: it needs {', '.join(bad)}, which failed")
                    continue
                if all(done(n) for n in needs[r["name"]]):
                    todo.remove(r)
                    return r
            return None if todo else False

    def execute(r, gpu):
        nonlocal finished
        name, folder = r["name"], f"{OUT}/{r['name']}"
        shutil.rmtree(folder, ignore_errors=True)               # leftovers of an interrupted run
        args = [VOL if x == "VOLUMES" else x.replace("TUNED", OUT) for x in r["args"]]
        cmd = [sys.executable, f"{CODE}/bin/thesis-gs", *args, "--data_dir", DATA, "--local_dir", LOCAL,
               "--ib_dir", IB, "--out", folder, *EXTRA]
        env = dict(os.environ, PYTHONPATH=f"{CODE}/src")
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        print(f"[{time.strftime('%b %d %H:%M')}] START {name} on GPU {gpu or '-'} (about {r['est_min'] / 60:.1f} h on a T4)")
        t0 = time.time()
        with open(f"{OUT}/logs/{name}.log", "w") as log:
            log.write(" ".join(cmd) + "\n\n")
            log.flush()
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        minutes = (time.time() - t0) / 60
        with lock:
            if code == 0:
                with open(f"{folder}/DONE", "w") as f:
                    json.dump({"minutes": round(minutes, 1), "gpu": gpu}, f)
                finished += 1
                print(f"[{time.strftime('%b %d %H:%M')}] DONE  {name} in {minutes:.0f} min ({finished} of {total})")
            else:
                failed.append(name)
                tail = open(f"{OUT}/logs/{name}.log").read().strip().splitlines()[-4:]
                print(f"[{time.strftime('%b %d %H:%M')}] FAILED {name}, log: {OUT}/logs/{name}.log\n    " + "\n    ".join(tail))
            pack()

    def worker(gpu):
        while True:
            r = take()
            if r is False:
                return
            if r is None:
                time.sleep(2)
                continue
            try:
                execute(r, gpu)
            except Exception as e:                              # never leave a waiting run stuck
                with lock:
                    failed.append(r["name"])
                    print(f"FAILED {r['name']}: {e}")

    ts = [threading.Thread(target=worker, args=(g,)) for g in ids]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if mode == "check":
        compare()
    else:
        report()
    pack()
    print(f"\nPlease send back: {WORK}/icml_results.zip")
    if failed:
        sys.exit(f"{len(failed)} run(s) did not finish: {', '.join(failed)}. Run the same command again to retry them.")


def compare():
    lines = [f"{'Run':34s} {'Ours (Kaggle T4)':>18s} {'Here':>18s}   Result"]
    for name, task, where, col, want, label in EXPECT:
        try:
            rows = list(csv.DictReader(open(f"{OUT}/{name}/{task}/results.csv")))
            got = [float(r[col]) for r in rows if all(r[k] == v for k, v in where.items())]
        except (OSError, KeyError, ValueError):
            got = []
        ok = len(got) == len(want) and all(abs(a - b) <= 0.2 for a, b in zip(got, want))
        f = lambda v: " / ".join(f"{x:.2f}" for x in v) or "no result"
        lines.append(f"{label:34s} {f(want):>18s} {f(got):>18s}   {'PASS' if ok else 'DIFFERENT'}")
    lines.append("PSNR in dB. PASS means within 0.2 dB.")
    text = "\n".join(lines)
    open(f"{OUT}/check.txt", "w").write(text + "\n")
    print("\n" + text)


def report():
    folders = [d for d in glob.glob(f"{OUT}/*")
               if done(os.path.basename(d)) and not os.path.basename(d).startswith("check_")]
    if not folders:
        return
    code = """
import os, sys
sys.path.insert(0, sys.argv[1])
import icml_report as rep
out, folders = sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
md = ['# ICML results', '']
for task, make in (('scatter3d', rep.scatter_report), ('ns4d', rep.flow_report)):
    df = rep.load(folders, task)
    if not df.empty:
        make(df, out, md)
open(os.path.join(out, 'report.md'), 'w').write(chr(10).join(md))
"""
    r = subprocess.run([sys.executable, "-c", code, f"{CODE}/bin", f"{OUT}/report", *folders], capture_output=True, text=True)
    print(f"report: {OUT}/report/report.md" if r.returncode == 0 else
          "The summary report could not be made. The results are not affected.\n" + r.stderr[-600:])


def pack():
    tmp = f"{WORK}/icml_results.zip.part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(f"{OUT}/**/*", recursive=True):
            if os.path.isfile(f) and not f.endswith((".pt", ".npy")):
                z.write(f, os.path.relpath(f, OUT))
        for f in ("versions.txt",):
            if os.path.exists(f"{WORK}/{f}"):
                z.write(f"{WORK}/{f}", f)
    os.replace(tmp, f"{WORK}/icml_results.zip")


def status():
    for mode in ("check", "3d", "flow"):
        rs = runs_of(mode)
        n = sum(done(r["name"]) for r in rs)
        if mode == "flow" and not n:
            continue
        print(f"\n{mode}: {n} of {len(rs)} done")
        for r in rs:
            log = f"{OUT}/logs/{r['name']}.log"
            state = "done" if done(r["name"]) else ("started, not finished" if os.path.exists(log) else "not started")
            print(f"  {r['name']:28s} {state}")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    {"data": data, "status": status}.get(sys.argv[1], lambda: run(sys.argv[1]))()
PY
}

setup() {
  command -v git >/dev/null || die "git is not installed."
  command -v "$PYTHON" >/dev/null || die "$PYTHON was not found. Set PYTHON=/path/to/python3."
  "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "Python 3.10 or newer is needed. Set PYTHON=/path/to/python3."
  say "Code (fixed version ${COMMIT:0:7})"
  [ -d "$CODE/.git" ] || git clone -q "$REPO" "$CODE"
  git -C "$CODE" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$CODE" fetch -q origin
  git -C "$CODE" checkout -q "$COMMIT"
  say "Python packages (several GB, a few minutes)"
  [ -x "$PY" ] || "$PYTHON" -m venv "$VENV" || die "Could not make a virtual environment. Load a full Python module, or set PYTHON."
  "$PY" -m pip install -q --upgrade pip
  # Same PyTorch as all our earlier results. With 2.16 the 3D Gaussian fits came out about 0.5 dB lower (tested Dec 22).
  if [ -n "${TORCH_INDEX:-}" ]; then "$PY" -m pip install -q --force-reinstall "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
  else "$PY" -m pip install -q "torch==$TORCH_VERSION"; fi
  "$PY" -m pip install -q -r "$CODE/requirements.txt" tabulate
  say "Data"
  mkdir -p "$WORK/data"
  "$PY" "$WORK/helper.py" data
  { echo "commit $COMMIT"; "$PY" --version; "$PY" -m pip freeze; } > "$WORK/versions.txt"
  touch "$WORK/.setup_done"
  say "Setup finished. Next, on a GPU: bash run_icml_experiments.sh check"
}

gpu_test() {
  [ -n "${ALLOW_CPU:-}" ] && return
  "$PY" - <<'PY' || die "PyTorch cannot use the GPU. If the driver is old, run setup again with TORCH_INDEX=https://download.pytorch.org/whl/cu126"
import sys, torch
if not torch.cuda.is_available():
    sys.exit(1)
x = torch.randn(512, 512, device="cuda"); (x @ x).sum().item(); torch.fft.rfft2(x).abs().sum().item()
p = torch.cuda.get_device_properties(0)
print(f"PyTorch {torch.__version__}, {torch.cuda.device_count()} GPU(s), first: {p.name}, {p.total_memory / 1e9:.0f} GB")
if p.total_memory < 14e9:
    print("WARNING: less than 16 GB of GPU memory. The larger runs may not fit.")
PY
}

case "$MODE" in
  setup) write_helper; setup ;;
  check|3d|flow)
    [ -f "$WORK/.setup_done" ] || die "Run this first: bash run_icml_experiments.sh setup"
    write_helper; gpu_test; "$PY" "$WORK/helper.py" "$MODE" ;;
  status)
    [ -f "$WORK/.setup_done" ] || die "Run this first: bash run_icml_experiments.sh setup"
    write_helper; "$PY" "$WORK/helper.py" status ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//' ;;
esac

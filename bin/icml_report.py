#!/usr/bin/env python3
"""Tables and the DOF figure for the ICML revision, from the output folders of the icml_* sessions.

    python bin/icml_report.py out/icml2_04_ref3d out/icml2_06_sweep_small ... --out report_icml

Writes to --out: scatter_arms.csv (mean per condition), scatter_paired.csv (paired differences over volumes with
t 95% CIs), dof_curve.png (PSNR against degrees of freedom, one panel per object class x noise level),
flow_metrics.csv and flow_paired.csv (if flow runs are present), and report.md with everything in one place.
Paired differences are over the same test volumes (3D) or seed-averaged flows (flow); CI = mean +- t(0.975, n-1) SE.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats


PRIOR = {"_none": "no prior", "": "l1", "_tvonly": "TV", "_tv": "l1 + TV"}
ARMS = [k + p for k in ("grid", "gaussians") for p in PRIOR]


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return dict(diff=float(x.mean()) if len(x) else np.nan, lo=np.nan, hi=np.nan, n=len(x), wins=int((x > 0).sum()))
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(diff=x.mean(), lo=x.mean() - h, hi=x.mean() + h, n=len(x), wins=int((x > 0).sum()))


def load(folders, task):
    dfs = []
    for f in folders:
        for p in glob.glob(os.path.join(f, "**", task, "results.csv"), recursive=True):
            d = pd.read_csv(p)
            d["run"] = os.path.basename(os.path.dirname(os.path.dirname(p)))
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def scatter_report(df, out, md):
    df = df[df["method"].isin(ARMS) & ~df["run"].str.startswith("tune")]
    if df.empty:
        return
    df = df.copy()
    df["blur_sigma"] = df.get("blur_sigma", 0).fillna(0)
    df["cls"] = np.where(df["blur_sigma"] > 0, "smooth", "binary")
    df["frozen"] = df["run"].str.startswith("frozen")
    df["variant"] = np.where(df["frozen"], df["run"].str.extract(r"frozen_(\w+?)_s\d+")[0], "")
    df["snr"] = df["noise_rel"].map({0.02: "34 dB", 0.1: "20 dB"}).fillna(df["noise_rel"].astype(str))
    key = ["cls", "snr", "method", "variant", "n_params"]
    main = df[~df["frozen"]]
    # one row per (volume, condition); n_params of Gaussian arms varies a little per volume -> group by n_final
    main = main.assign(size=np.where(main["method"].str.startswith("grid"), "down" + main["down"].astype(int).astype(str),
                                     "n" + main["n_final"].fillna(0).astype(int).astype(str)))
    summ = main.groupby(["cls", "snr", "method", "size"]).agg(
        psnr=("psnr", "mean"), ssim=("ssim", "mean"), n_params=("n_params", "mean"), n_vol=("sample", "nunique"),
        l1=("l1", "first"), tv=("tv", "first")).reset_index()
    summ.round(4).to_csv(os.path.join(out, "scatter_arms.csv"), index=False)
    md += ["## 3D scattering: arms (mean over test volumes)", "", summ.round(3).to_markdown(index=False), ""]

    rows = []
    piv = main.pivot_table(index=["cls", "snr", "sample"], columns=["method", "size"], values="psnr")
    for (cls, snr), g in piv.groupby(level=[0, 1]):
        cols = g.dropna(axis=1, how="all").columns
        ref = [c for c in cols if c == ("grid_tv", "down1")]
        for c in cols:
            if c[0] == "gaussians_tv" and ref:
                rows.append({"cls": cls, "snr": snr, "comparison": f"gaussians_tv {c[1]} - grid_tv down1",
                             **ci(g[c] - g[ref[0]])})
            if c[0] == "gaussians_tv" and ("gaussians", c[1]) in cols:
                rows.append({"cls": cls, "snr": snr, "comparison": f"TV gain for Gaussians {c[1]}",
                             **ci(g[c] - g[("gaussians", c[1])])})
        for kind, size in (("grid", "down1"), ("gaussians", "n5500")):        # each prior against no prior
            for p, label in PRIOR.items():
                if p != "_none" and (kind + p, size) in cols and (kind + "_none", size) in cols:
                    rows.append({"cls": cls, "snr": snr, "comparison": f"{kind}: {label} - no prior",
                                 **ci(g[(kind + p, size)] - g[(kind + "_none", size)])})
        for p, label in PRIOR.items():                                         # same prior, other substrate
            a, b = ("gaussians" + p, "n5500"), ("grid" + p, "down1")
            if p != "_tv" and a in cols and b in cols:
                rows.append({"cls": cls, "snr": snr, "comparison": f"Gaussians - grid, both with {label}",
                             **ci(g[a] - g[b])})
        if ("grid_tv", "down1") in cols and ("grid", "down1") in cols:
            rows.append({"cls": cls, "snr": snr, "comparison": "TV gain for grid",
                         **ci(g[("grid_tv", "down1")] - g[("grid", "down1")])})
    fr = df[df["frozen"]]
    if not fr.empty:
        pv = fr.pivot_table(index=["snr", "sample"], columns="variant", values="psnr")
        for snr, g in pv.groupby(level=0):
            for v in [c for c in g.columns if c != "free"]:
                if "free" in g:
                    rows.append({"cls": "binary", "snr": snr, "comparison": f"frozen geometry: {v} emits amplitudes - free amplitudes",
                                 **ci(g[v] - g["free"])})
        md += ["## Frozen geometry (item 3)", "",
               fr.groupby(["snr", "variant"])[["psnr", "ssim", "net_params"]].mean().round(3).to_markdown(), ""]
    if rows:
        pr = pd.DataFrame(rows)
        pr.round(3).to_csv(os.path.join(out, "scatter_paired.csv"), index=False)
        md += ["## 3D scattering: paired differences (PSNR dB, t 95% CI, wins = volumes with diff > 0)", "",
               pr.round(3).to_markdown(index=False), ""]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = summ[["cls", "snr"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), squeeze=False)
    style = {"grid_none": ("#bbbbbb", "s", ":"), "grid_tvonly": ("#555555", "^", "-."),
             "gaussians_none": ("#b9d3ef", "o", ":"), "gaussians_tvonly": ("#3d7cc9", "^", "-."),
             "grid": ("#888888", "s", "--"), "grid_tv": ("#222222", "s", "-"),
             "gaussians": ("#6a9fd8", "o", "--"), "gaussians_tv": ("#1f4e9c", "o", "-")}
    for ax, (cls, snr) in zip(axes[0], panels):
        s = summ[(summ.cls == cls) & (summ.snr == snr)]
        for m, (c, mk, ls) in style.items():
            d = s[s.method == m].sort_values("n_params")
            if len(d):
                ax.plot(d.n_params, d.psnr, ls, marker=mk, color=c, label=f"{m.split('_')[0]}, {PRIOR[m[len(m.split('_')[0]):]]}")
        ax.set_xscale("log")
        ax.set_xlabel("degrees of freedom")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"{cls} objects, SNR {snr}", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dof_curve.png"), dpi=150)
    md += ["![DOF curve](dof_curve.png)", ""]


def flow_report(df, out, md):
    df = df[(df["obs_ratio"] == 0.1) & df["run"].str.startswith(("final", "baseline"))]
    if df.empty:
        return
    if "transport_reg" not in df:
        df = df.assign(transport_reg=0.0)
    df = df.assign(transport_reg=df["transport_reg"].fillna(0))
    df = df.assign(deform=df["deform"] + np.where(df["transport_reg"] > 0, " + transport", ""))
    df = df.assign(ens_err=np.abs(np.log10(df["enstrophy_ratio_test"])))
    cols = {"heldout_frames_psnr": "test PSNR", "heldout_frames_ssim": "test SSIM", "spec_log_err": "spectrum err",
            "enstrophy_ratio_test": "enstrophy ratio", "ens_err": "|log10 enstrophy ratio|",
            "train_unobs_psnr": "inpainting PSNR",
            "transport_residual": "transport residual"}
    cols = {k: v for k, v in cols.items() if k in df}
    per = df.groupby(["deform", "sample"])[list(cols)].mean()
    tab = per.groupby("deform").mean().rename(columns=cols)
    for c, name in (("temporal_reg", "smoothness weights"), ("transport_reg", "transport weights")):
        tab[name] = df.groupby("deform")[c].apply(lambda s: ",".join(f"{v:g}" for v in sorted(s.unique())))
    tab["minutes"] = df.groupby("deform")["time_s"].mean() / 60
    tab["flows"] = df.groupby("deform")["sample"].nunique()
    tab.round(4).to_csv(os.path.join(out, "flow_metrics.csv"))
    md += ["## Flow (10% observed, seed-averaged per flow, then mean over flows)", "", tab.round(3).to_markdown(), "",
           "Spectrum err: E(k) = sum over the shell round(|k|) = k of |w_hat(k)|^2 / (2|k|^2), w_hat = FFT2(w)/(HW), "
           "k = 1..64 on the 2pi box; spectra averaged over the test frames of a flow; error = mean over k = 1..32 with "
           "E_gt(k) > 1e-8 max E_gt of |log10(E_rec(k)/E_gt(k))|. Enstrophy Z = mean(w^2)/2 per frame; ratio Z_rec/Z_gt "
           "averaged over test frames. Lower error is better for both; higher is better for PSNR/SSIM.", ""]
    rows = []
    kinds = per.index.get_level_values(0).unique()
    for a in kinds:
        for b in kinds:
            if a < b:
                for c, name in cols.items():
                    x = per.loc[a][c] - per.loc[b][c]
                    rows.append({"comparison": f"{a} - {b}", "metric": name, **ci(x.dropna())})
    pr = pd.DataFrame(rows)
    pr.round(4).to_csv(os.path.join(out, "flow_paired.csv"), index=False)
    md += ["## Flow: paired differences over flows (t 95% CI)", "", pr.round(3).to_markdown(index=False), ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="report_icml")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ["# ICML revision results", ""]
    for task, report in (("scatter3d", scatter_report), ("ns4d", flow_report)):
        df = load(a.folders, task)
        if len(df):                                           # a part of the experiments may have only one of the two
            report(df, a.out, md)
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

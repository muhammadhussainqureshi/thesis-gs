#!/usr/bin/env python3
"""Tables for the fractional-memory and neural-operator runs (icml3_*), with the per-flow runs next to them.

    python bin/icml3_report.py <output folders> --out report_icml3

report.md: mean metrics per setting and model, and the planned paired comparisons over flows (seeds averaged first,
t 95% CI). 'success' is the rule fixed before the runs: at least 10 flows, gain >= 0.5 dB, CI above 0. Tuning and
check runs are left out."""
import argparse
import os

import pandas as pd

from icml_report import ci, load

KEY = ["frames", "obs_ratio", "reynolds", "ns_noise"]
COLS = {"heldout_frames_psnr": "hidden frames, PSNR", "train_unobs_psnr": "hidden pixels, PSNR",
        "spec_log_err": "spectrum error", "transport_residual": "transport residual"}


def table(folders):
    d = pd.concat([load(folders, "ns4d"), load(folders, "ns_operator")], ignore_index=True)
    if d.empty:
        return d
    d = d[~d["run"].str.startswith(("tune", "check"))].copy()
    for c, v in dict(frames=21, reynolds=200.0, ns_noise=0.0, test_set="official", transport_reg=0.0,
                     prior=None).items():                     # columns that older runs do not have
        d[c] = d[c].where(d[c].notna(), v) if c in d else v
    refined = d["deform"].str.endswith("_refined")
    tr = (d["transport_reg"] > 0) & ~refined | (d["prior"] == "transport")
    d["model"] = d["deform"] + tr.map({True: " + transport", False: ""})
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="report_icml3")
    a = ap.parse_args()
    d = table(a.folders)
    if d.empty:
        raise SystemExit("no finished flow or operator runs in these folders")
    os.makedirs(a.out, exist_ok=True)
    md, rows = ["# Fractional memory and neural operator: results", ""], []
    for (test_set, *key), g in d.groupby(["test_set"] + KEY):
        per = g.groupby(["model", "sample"])[list(COLS)].mean()               # seeds averaged
        t = per.groupby("model").mean().rename(columns=COLS)
        t["flows"] = per.groupby("model").size()
        t["seeds"] = g.groupby("model")["seed"].nunique()
        name = f"{key[0]:g} frames, {key[1]:.0%} observed, Re {key[2]:g}, noise {key[3]:g}, {test_set} flows"
        md += [f"## {name}", "", t.sort_values(COLS["heldout_frames_psnr"], ascending=False).round(3).to_markdown(), ""]
        models = set(t.index)

        def pair(what, x, y):
            if x in models and y in models:
                r = ci((per.loc[x] - per.loc[y])["heldout_frames_psnr"].dropna())
                rows.append({"setting": name, "comparison": what, "first": x, "second": y, **r,
                             "success": bool(r["n"] >= 10 and r["diff"] >= 0.5 and r["lo"] > 0)})

        for m in sorted(models):
            if "frac1" in m:
                pair("learned order - order 1", m.replace("frac1", "frac"), m)
            if "_gauss" in m:
                pair("Gaussians - pixels", m, m.replace("_gauss", "_grid"))
            if m.endswith(" + transport"):
                pair("transport - without", m, m[:-len(" + transport")])
            if m.endswith("_refined + transport"):
                pair("refined - operator alone", m, m[:-len("_refined + transport")])
                for k in ("interp_tr", "gru + transport", "grid + transport"):
                    pair("operator, refined - per-flow method", m, k)
            elif m not in ("interp", "interp_tr"):
                pair("model - transported interpolation", m, "interp_tr")
    p = pd.DataFrame(rows)
    if len(p):
        p.round(4).to_csv(os.path.join(a.out, "paired.csv"), index=False)
        md += ["## Paired differences on hidden frames (dB)", ""]
        for what, g in p.groupby("comparison", sort=False):
            md += [f"### {what}", "", g.drop(columns="comparison").round(3).to_markdown(index=False), ""]
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

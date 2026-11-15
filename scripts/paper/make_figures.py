#!/usr/bin/env python
"""Paper figures for the 2026-11-16 anonymous-submission draft of MH-Guard (same data as 2026-11-15d; legend font raised from 8.5 to 9 pt, AuthorKit27: labels inside a figure at least 9 pt) (feedback v2 of 2026-11-15 + test-set numbers of the hand-off of 2026-11-14): plots only, no titles or
footers; every panel composed into one file; labels >= 9 pt at print size. Every number is read from the result files named below; nothing is typed in.
Changes from 2026-11-12: the role-specialized MAS figures (ladder, Fig. 4) read the TEST evaluation directory (eval_test_20261114T051101Z); Fig. 2(b)
also shows MH-Guard's AUROC (line MH_V1_RES_TASK, evaluated 2026-11-15 on the unchanged fits: eval_task_auroc_20261115/); the relaunch figure (Fig. 6)
is drawn from the scaled intervention study (p13_relaunch/scaled_20261114/ASR_DTEST_SCALED.json). Fig. 1 (overview) and Fig. 5 (TPR) are produced but not used.
Run:  python make_figures_20261115.py --repo <repo root> --out <figures dir>"""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
R = a.repo; OUT = a.out; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 330})
INK, GRID = "#222222", "#DDDDDD"
C_BG, C_REL, C_MH, C_FROZ, C_SUP, C_PEER = "#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#CC79A7", "#009E73"
COLW, TEXTW = 3.3, 6.95   # inches: AAAI column and text width

def tidy(ax, ygrid=True):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, colors=INK)
    if ygrid: ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

def J(path): return json.load(open(os.path.join(R, path)))

# ------------------------------------------------------------------ data
PA = J("results/phase2/bg_transfer_v1_train360/PAPER_AUC_BG_TRANSFER_PI_MMLU_train360_MHCORR.json")
EV = J("results/phase2/bg_transfer_v1_train360/EVAL_BG_TRANSFER_PI_MMLU_train360.json")
EVT = J("results/phase2/bg_transfer_v1_train360/eval_task_auroc_20261115/EVAL_BG_TRANSFER_PI_MMLU_train360_TASK.json")   # MH_V1_RES_TASK per-graph AUROC (2026-11-15)
SUITE = J("results/phase2/bg_suite_v1/BG_SUITE_SUMMARY.json")["benchmarks"]
TEST = "results/phase2/p12_dtest/eval_test_20261114T051101Z/"   # test split, opened once (hand-off of 2026-11-14)
LAD = J(TEST + "VISIBILITY_LADDER.json")
EQ7 = J(TEST + "EVAL_INPUT_EQ7.json")["summary"]
CUBE = J(TEST + "EVAL_P8_COMPONENT_CUBE_MHCORR.json")["summary"]
PAIR = J(TEST + "EVAL_METRIC_PAIRING_MHCORR.json")["summary"]
ASR = J("results/phase2/p13_relaunch/scaled_20261114/ASR_DTEST_SCALED.json")["families"]
BENCH = [("pi_csqa", "PI\nCSQA"), ("pi_mmlu", "PI\nMMLU"), ("pi_gsm8k", "PI\nGSM8K"), ("ta", "TA\nInjec."), ("ma", "MA\nPoison."), ("ma_csqa", "MA\nCSQA")]
FAMS = [("TRUTH", "truth\nexclusion"), ("ROLE", "role\nconfusion"), ("SELECT", "selective\ndistortion"), ("COLLUS", "collusion")]
A = [1, 2, 3, 4]

def bar_label(ax, x, v, dy=0.012, rot=0, fs=9):
    ax.text(x, v + dy, f"{v:.2f}", ha="center", va="bottom", fontsize=fs, color=INK, rotation=rot)

# ------------------------------------------------------------------ Fig. 1 overview (drawn)
def fig_overview():
    fig = plt.figure(figsize=(TEXTW, 1.8)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 29.5); ax.axis("off")
    def box(x, y, w, h, text, fc, ec, fs=9, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.9", fc=fc, ec=ec, lw=1.0, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4, linespacing=1.2, fontweight=("bold" if bold else "normal"))
    def arrow(p, q, color=INK, ls="-", lw=1.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, linestyle=ls, zorder=5))
    # inference row
    ax.text(1, 27.6, "Inference (each round of an interaction graph)", fontsize=9, fontweight="bold", color=INK, va="center")
    y, h = 17.6, 8.3
    xs = [(1, 19.5, "Interaction graph:\nmessages, edges,\nroles"), (23.5, 20, "Agent encoder\nrole-pair modulation\n+ residual connection"), (46.5, 20, "Role-pattern scorer\nMahalanobis distance\nto the role pattern"), (69.5, 13, "Clean-calibrated\nalert"), (85.5, 13.5, "Detect-then-\nrelaunch")]
    for x, w, t in xs: box(x, y, w, h, t, "#EEF3F8", "#3B5B7A")
    for i in range(len(xs) - 1):
        x0 = xs[i][0] + xs[i][1]; x1 = xs[i + 1][0]; arrow((x0 + 0.3, y + h / 2), (x1 - 0.3, y + h / 2))
    # training row
    ax.text(1, 11.9, "Training (normal graphs only)", fontsize=9, fontweight="bold", color=INK, va="center")
    y2, h2 = 1.0, 8.3
    xt = [(1, 19.5, "Normal interaction\ngraphs of the MAS"), (23.5, 20, "Other-role mixing:\nnormal message +\nmessage of another role"), (46.5, 20, "Supervised contrastive\nlearning (role = class,\nmixed copies = negatives)"), (69.5, 29.5, "Role pattern per role:\nmean and covariance of\nnormal representations")]
    for x, w, t in xt: box(x, y2, w, h2, t, "#F7F1E6", "#8A6D3B")
    for i in range(len(xt) - 1):
        x0 = xt[i][0] + xt[i][1]; x1 = xt[i + 1][0]; arrow((x0 + 0.3, y2 + h2 / 2), (x1 - 0.3, y2 + h2 / 2))
    # shared weights / pattern arrows
    arrow((33.5, y2 + h2 + 0.3), (33.5, y - 0.3), color="#555555", ls="--"); ax.text(34.6, 13.6, "shared weights", fontsize=9, color="#555555", va="center")
    arrow((69.5 + 29.5 / 2, y2 + h2 + 0.3), (46.5 + 10, y - 0.3), color="#555555", ls="--"); ax.text(72, 13.6, "role pattern", fontsize=9, color="#555555", va="center", ha="left")
    fig.savefig(os.path.join(OUT, "fig1_overview.png"), facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 2 attacker count (single column, two panels)
def fig_attacker_count():
    P = PA["summary"]; ceil = [PA["ceiling_with_K3_N8"][f"a{k}"] for k in A]
    bg = [P["BG_NATIVE_EQ7"][f"a{k}"]["mean_over_cp"]["paper_auc_mean"] for k in A]; bgsd = [P["BG_NATIVE_EQ7"][f"a{k}"]["mean_over_cp"].get("paper_auc_sd") or 0 for k in A]
    mh = [P["MH_V1_RES_TASK"][f"a{k}"]["mean_over_cp"]["paper_auc_mean"] for k in A]; mhsd = [P["MH_V1_RES_TASK"][f"a{k}"]["mean_over_cp"].get("paper_auc_sd") or 0 for k in A]
    def auroc_by_count(recs):
        agg = {}
        for rec in recs:
            byc = {}
            for g, v in rec["graph_auroc"].items():
                k = int(re.search(r"_a(\d)_", g).group(1)); byc.setdefault(k, []).append(v)
            for k, v in byc.items(): agg.setdefault(k, []).append(np.mean(v))
        return [float(np.mean(agg[k])) for k in A], [float(np.std(agg[k])) for k in A]
    au, ausd = auroc_by_count(EV["lines"]["BG_NATIVE_EQ7"]); aum, aumsd = auroc_by_count(EVT["lines"]["MH_V1_RES_TASK"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COLW, 1.45)); fig.subplots_adjust(left=0.15, right=0.98, top=0.93, bottom=0.57, wspace=0.5)
    ax1.plot(A, ceil, color="#777777", lw=0.8, ls=":", marker="_", ms=9, mew=1.2, label="ceiling of the top-3 rule", zorder=2); ax1.set_xlim(0.6, 4.45); ax2.set_xlim(0.6, 4.45)
    ax1.errorbar(A, bg, yerr=bgsd, color=C_BG, lw=1.4, marker="o", ms=4, capsize=2, label="corrected BlindGuard", zorder=4)
    ax1.errorbar(A, mh, yerr=mhsd, color=C_MH, lw=1.4, marker="s", ms=4, capsize=2, label="MH-Guard", zorder=5)
    for k, vb, vm in zip(A, bg, mh):
        up, dn = ((vb, C_BG), (vm, C_MH)) if vb >= vm else ((vm, C_MH), (vb, C_BG))
    ax1.set_ylim(0.35, 1.08); ax1.set_xticks(A); ax1.set_xlabel("malicious agents (of 8)"); ax1.set_ylabel("top-3 AUC"); tidy(ax1)
    ax1.text(0.02, 0.98, "(a)", transform=ax1.transAxes, fontsize=9, fontweight="bold", va="top")
    ax2.errorbar(A, au, yerr=ausd, color=C_BG, lw=1.4, marker="o", ms=4, capsize=2, zorder=4)
    ax2.errorbar(A, aum, yerr=aumsd, color=C_MH, lw=1.4, marker="s", ms=4, capsize=2, zorder=5)
    ax2.axhline(0.5, color="#777777", lw=0.7, ls=":"); ax2.text(0.7, 0.49, "chance", fontsize=9, color="#777777", ha="left", va="top")
    ax2.set_ylim(0.35, 1.08); ax2.set_xticks(A); ax2.set_xlabel("malicious agents (of 8)"); ax2.set_ylabel("AUROC"); tidy(ax2)
    ax2.text(0.02, 0.98, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")
    fig.legend(loc="lower center", ncol=2, frameon=False, handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(0.55, -0.01))
    fig.savefig(os.path.join(OUT, "fig2_attacker_count.png"), facecolor="white"); plt.close(fig)
    return dict(bg=bg, mh=mh, ceil=ceil, auroc_bg=au, auroc_mh=aum)

# ------------------------------------------------------------------ Fig. 3 six attacks (single column since 2026-11-12)
def fig_six_attacks():
    names = [b for b, _ in BENCH]; x = np.arange(len(names)); W = 0.2
    cols = [("paper", "BlindGuard, reported", "white", "//"), ("released", "released BlindGuard", C_REL, None), ("port", "corrected BlindGuard", C_BG, None), ("mh", "MH-Guard", C_MH, "..")]
    def val(b, key, which):
        e = SUITE[b]
        if key == "paper": return (e["paper_auc_pct"] / 100, None) if which == "mean" else (None, None)
        if key == "released": r = e.get("as_released"); return ((r["paper_auc_mean_over_rounds"], None) if which == "mean" else (r["paper_auc_cp1"], None)) if r else (None, None)
        line = "BG_NATIVE_EQ7" if key == "port" else "MH_V1_RES_TASK"; o = e["ours"][line]
        return (o["mean_over_cp"], o.get("mean_over_cp_sd")) if which == "mean" else (o["cp1"], o.get("cp1_sd"))
    fig, ax = plt.subplots(figsize=(COLW, 1.8)); fig.subplots_adjust(left=0.16, right=0.99, top=0.69, bottom=0.25)
    for j, (key, lab, c, hatch) in enumerate(cols):
        for i, b in enumerate(names):
            v, sd = val(b, key, "mean"); xx = x[i] + (j - 1.5) * W
            if v is None: ax.text(xx, 0.505, "n/a", ha="center", va="bottom", fontsize=9, color="#777777", rotation=90); continue
            ax.bar(xx, v, W * 0.9, facecolor=c, edgecolor=INK, lw=0.5, hatch=hatch, zorder=3, yerr=(sd if sd else None), error_kw=dict(lw=0.6, capsize=1.5))
            f, _ = val(b, key, "first")
            if f is not None: ax.plot([xx - W * 0.42, xx + W * 0.42], [f, f], color=INK, lw=1.3, zorder=5)
    ax.set_ylim(0.5, 1.02); ax.set_xticks(x); ax.set_xticklabels([l for _, l in BENCH]); ax.set_ylabel("top-3 AUC"); tidy(ax)
    handles = [Patch(facecolor=c, edgecolor=INK, hatch=h, label=l) for _, l, c, h in cols] + [Line2D([0], [0], color=INK, lw=1.3, label="first round")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.1, handletextpad=0.4, columnspacing=0.8, labelspacing=0.25)
    fig.savefig(os.path.join(OUT, "fig3_six_attacks.png"), facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 4 visibility ladder (single column, the four new attacks only; B1 of 2026-11-12)
def fig_ladder():
    rungs = [("peer", "contextual similarity", C_PEER, "//"), ("pattern", "role-pattern score", C_FROZ, None),
             ("bg", "corrected BlindGuard", C_BG, None), ("mh", "MH-Guard", C_MH, ".."), ("sup", "supervised upper bound", C_SUP, "xx")]
    SRC = {"peer": EQ7["MHCORR_INPUT_CUR_EQ7_GLOBALCAL"], "pattern": CUBE["MHCORR_INPUT_MAHALANOBIS_NO_ENCODER"],
           "bg": CUBE["MHCORR_CUBE_BG_noise_Eq7"], "mh": CUBE["MHCORR_CUBE_MH_MIX_Maha"]}
    def four(f, key):
        if key == "sup": return LAD["marble"][f]["R3_probe"]["top3"]["mean_over_cp"], 0.0
        e = SRC[key][f"auc_{f}"]; return e["mean"], e.get("sd", 0.0)
    fig = plt.figure(figsize=(COLW, 1.75)); ax = fig.add_axes([0.165, 0.24, 0.825, 0.39])
    x = np.arange(len(FAMS)); n = len(rungs); W = 0.16
    for j, (key, lab, c, hatch) in enumerate(rungs):
        for i, (f, _) in enumerate(FAMS):
            v, sd = four(f, key); xx = x[i] + (j - (n - 1) / 2) * W
            ax.bar(xx, v, W * 0.9, facecolor=c, edgecolor=INK, lw=0.5, hatch=hatch, zorder=3)
            if sd > 0: ax.errorbar(xx, v, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
    ax.axhline(0.5, color="#777777", lw=0.7, ls=":"); ax.set_ylim(0.0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in FAMS]); ax.set_ylabel("top-3 AUC"); tidy(ax)
    fig.legend(handles=[Patch(facecolor=c, edgecolor=INK, hatch=h, label=l) for _, l, c, h in rungs], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=0.9, handletextpad=0.4, columnspacing=0.6, labelspacing=0.3)
    fig.savefig(os.path.join(OUT, "fig4_ladder.png"), facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 5 true-positive rate per attack at 5 % and 1 % (single column, two panels)
def fig_tpr():
    lines = [("MHCORR_CUBE_BG_noise_Eq7", "corrected BlindGuard", C_BG), ("MHCORR_INPUT_MAHALANOBIS_NO_ENCODER", "role-pattern score, no encoder", C_FROZ), ("MHCORR_CUBE_MH_MIX_Maha", "MH-Guard", C_MH)]
    fig, axs = plt.subplots(2, 1, figsize=(COLW, 3.0), sharex=True); fig.subplots_adjust(left=0.165, right=0.99, top=0.87, bottom=0.14, hspace=0.2)
    x = np.arange(4); W = 0.26
    for ax, al, lab in zip(axs, ("05", "01"), ("5 %", "1 %")):
        for j, (ln, name, c) in enumerate(lines):
            for i, (f, _) in enumerate(FAMS):
                m = PAIR[ln][f"tpr{al}_{f}"]["mean"]; sd = PAIR[ln][f"tpr{al}_{f}"]["sd"] or 0; xx = x[i] + (j - 1) * W
                ax.bar(xx, m, W * 0.9, facecolor=c, edgecolor=INK, lw=0.5, zorder=3, yerr=(sd if sd > 0 else None), error_kw=dict(lw=0.6, capsize=1.5))
                bar_label(ax, xx, m, dy=0.035 if sd > 0 else 0.02, rot=90)
        ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel(f"TPR at {lab}"); tidy(ax)
        ax.text(0.01, 0.97, "(a)" if al == "05" else "(b)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    axs[1].set_xticks(x); axs[1].set_xticklabels([l for _, l in FAMS])
    order = [lines[0], lines[2], lines[1]]
    fig.legend(handles=[Patch(facecolor=c, edgecolor=INK, label=l) for _, l, c in order], loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=2, frameon=False, handlelength=1.3, columnspacing=1.0)
    fig.savefig(os.path.join(OUT, "fig5_tpr.png"), facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 6 detect-then-relaunch (single column; scaled intervention study, 10 test tasks x 1 block x 4 attacks)
def fig_relaunch():
    fig = plt.figure(figsize=(COLW, 1.5)); ax = fig.add_axes([0.165, 0.28, 0.825, 0.42])
    x = np.arange(len(FAMS)); W = 0.2
    arms = [("attack", "ci95_attack", "attacked", C_BG, None), ("relaunch", "ci95_relaunch", "detect-then-relaunch", C_MH, ".."), ("random", "ci95_random", "random relaunch", C_FROZ, None), ("clean_twin", "ci95_clean", "matched normal episode", "#BBBBBB", "//")]
    for j, (key, ci, lab, c, hatch) in enumerate(arms):
        for i, (f, _) in enumerate(FAMS):
            e = ASR[f]; v = e[key]; lo, hi = e[ci]; xx = x[i] + (j - 1.5) * W
            ax.bar(xx, v, W * 0.9, facecolor=c, edgecolor=INK, lw=0.5, hatch=hatch, zorder=3)
            ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticks(x); ax.set_xticklabels([l for _, l in FAMS]); ax.set_ylabel("attack success rate"); tidy(ax)
    leg = fig.legend(handles=[Patch(facecolor=c, edgecolor=INK, hatch=h, label=l) for _, _, l, c, h in arms], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=0.9, handletextpad=0.35, columnspacing=0.6, labelspacing=0.3)
    fig.canvas.draw(); print("fig6 legend width in:", round(leg.get_window_extent().width / fig.dpi, 2), "of", COLW)
    fig.savefig(os.path.join(OUT, "fig6_relaunch.png"), facecolor="white"); plt.close(fig)
    return {f: {k: ASR[f][k] for k in ("attack", "relaunch", "random", "clean_twin", "harm_removed", "harm_removed_random")} for f, _ in FAMS}

fig_overview(); d = fig_attacker_count(); fig_six_attacks(); fig_ladder(); fig_tpr(); r = fig_relaunch()
print("attacker-count values used (mean over rounds):", {k: [round(v, 3) for v in d[k]] for k in d})
print("relaunch values used:", r)
print("written to", OUT)

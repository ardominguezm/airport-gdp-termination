"""Manuscript figures from the files in data/ and results/ (no download).

Run from the repository root:  python scripts/figures_manuscript.py [output_folder]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
W1, W2 = 90 * MM, 190 * MM
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#8c5bd6"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.titlelocation": "left", "axes.titleweight": "bold",
})
EXT = json.loads((RES / "extended_analyses" / "extended_analyses.json").read_text())


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("saved", OUT / name)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def km(t, d, grid):
    t, d = np.asarray(t, float), np.asarray(d, int)
    S, var, out = 1.0, 0.0, {0.0: (1.0, 1.0, 1.0)}
    for u in np.unique(t[d == 1]):
        n, k = (t >= u).sum(), ((t == u) & (d == 1)).sum()
        S *= 1 - k / n
        var += k / (n * (n - k)) if n > k else 0
        se = np.sqrt(var) / abs(np.log(S)) if 0 < S < 1 else 0
        out[u] = (S, S ** np.exp(1.96 * se), S ** np.exp(-1.96 * se))
    keys = np.array(sorted(out))
    S, lo, hi = map(np.array, zip(*[out[keys[keys <= g].max()] for g in grid]))
    return 1 - S, 1 - hi, 1 - lo


# --- Figure 1: shares by airport, positive excess over the baseline -------------------------------
sh = EXT["airport_shares"]
a_ = sh["elapsed_after_C_positive"]
order = sorted([k for k in a_ if k != "pooled"], key=lambda k: a_[k]["pct"])
fig, axes = plt.subplots(1, 2, figsize=(W2, 66 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, key, title, xmax in [(axes[0], "departing_from_R_positive", "a  Full delay of flights departing from $R$", 50),
                             (axes[1], "elapsed_after_C_positive", "b  Delay elapsed after confirmation $C$", 50)]:
    s = sh[key]
    ax.grid(False)
    ax.grid(True, axis="x")
    p = s["pooled"]
    ax.axvspan(p["ci"][0], p["ci"][1], color=BLUE, alpha=0.12, lw=0)
    ax.axvline(p["pct"], color=BLUE, lw=0.8)
    yy = np.arange(len(order))
    v = np.array([s[k]["pct"] for k in order])
    lo = np.array([s[k]["ci"][0] for k in order])
    hi = np.array([s[k]["ci"][1] for k in order])
    ax.errorbar(v, yy, xerr=[v - lo, hi - v], fmt="o", color=INK, ms=4, elinewidth=0.8, capsize=0)
    ax.text(p["pct"] + 0.8, len(order) - 0.45, f"all airports {p['pct']:.1f}%", color=BLUE, fontsize=7, va="center")
    ax.set_xlim(0, xmax)
    ax.set_title(title)
    ax.set_xlabel("Share of positive excess delay (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(labelcolor=INK)
axes[0].set_yticks(np.arange(len(order)), [f"{k}  (n = {a_[k]['n']})" for k in order])
axes[0].set_ylim(-0.6, len(order) - 0.1)
save(fig, "fig_postR_share_airport")

# --- Figure 2: recurrence of adverse weather (Kaplan-Meier) with numbers at risk ------------------
dR = pd.read_csv(RES / "attributable_delay_relapse_taf" / "relapse_durations_R60.csv")
dT = pd.read_csv(RES / "attributable_delay_relapse_taf" / "relapse_durations_first_good.csv")
g = np.arange(0, 361, 5)
marks = list(range(0, 361, 60))
from matplotlib.transforms import blended_transform_factory as blend
fig, (b1, b2) = plt.subplots(1, 2, figsize=(W2, 84 * MM), gridspec_kw={"wspace": 0.10})
fig.subplots_adjust(bottom=0.34)
rows1 = [(dT, ORANGE, "--", "First favorable observation"), (dR, BLUE, "-", "Confirmed recovery ($R$ + 60 min)")]
types = [("wind", "Wind", BLUE, "-"), ("thunderstorm", "Thunderstorm", ORANGE, "--"),
         ("ceiling_vis", "Ceiling/visibility", AQUA, ":")]
rows2 = [(dR[dR["wx_type"] == k], c, ls, lab) for k, lab, c, ls in types]
for ax, rows in ((b1, rows1), (b2, rows2)):
    tr = blend(ax.transData, ax.transAxes)
    ax.text(-0.02, -0.30, "Number at risk", transform=ax.transAxes, fontsize=6.5, color=INK2, ha="left")
    for j, (df, col, ls, lab) in enumerate(rows):
        F, lo, hi = km(df["t_min"], df["event"], g)
        t, dd = df["t_min"].to_numpy(), df["event"].to_numpy()
        ax.fill_between(g / 60, 100 * lo, 100 * hi, step="post", color=col, alpha=0.13, lw=0)
        ax.step(g / 60, 100 * F, where="post", color=col, ls=ls,
                label=f"{lab} (n = {len(df)}; {int(dd.sum())} events, {int((dd == 0).sum())} censored)")
        y = -0.38 - 0.075 * j
        for u in marks:
            n = int((t >= u).sum()) if u > 0 else len(t)
            ax.text(u / 60, y, str(n), transform=tr, fontsize=6.3, ha="center", color=col)
    ax.axvline(2, color=NEUTRAL, lw=0.6, ls=":")
    ax.set_xlim(0, 6)
    ax.set_xticks(range(7))
    ax.set_xlabel("Hours since origin")
    ax.set_ylim(0, 80)
    h_, l_ = ax.get_legend_handles_labels()
    ax.legend(h_[::-1], l_[::-1], loc="upper left", frameon=False, fontsize=6.3)
b1.set_title("a  Origin of the clock")
b2.set_title("b  By program type, from confirmed recovery")
b1.set_ylabel("Cumulative probability of recurrence\nof adverse weather (%)")
b2.tick_params(labelleft=False)
save(fig, "fig_relapse_survival")

# --- Figure 3: new restrictions after cancellation, new GDPs and ground stops separately ----------
d = pd.read_csv(RES / "ground_stops_tradeoff" / "reintervention_episodes.csv")
d["metar_relapse"] = d["metar_relapse"].map({True: True, False: False, "True": True, "False": False})
grp = [("All cancellations", d)]
grp += [(lab, d[d["wx_type"] == k]) for k, lab in [("thunderstorm", "Thunderstorm"), ("ceiling_vis", "Ceiling/visibility"),
                                                   ("wind", "Wind"), ("other", "Other weather")]]
grp += [("Adverse weather within 6 h", d[d["metar_relapse"] == True]),  # noqa: E712
        ("No adverse weather within 6 h", d[d["metar_relapse"] == False])]  # noqa: E712
rows = []
for lab, gg in grp:
    n = len(gg)
    r = []
    for col in ("gdp_6h", "gs_6h", "any_6h"):
        r.append(wilson(int(gg[col].sum()), n) + (int(gg[col].sum()),))
    rows.append((lab, n, r))
rows = rows[::-1]
bg = json.loads((RES / "ground_stops_tradeoff" / "paper27.json").read_text())["reintervention"]["background_gs_6h_mean"]
fig, ax = plt.subplots(figsize=(W2 * 0.62, 72 * MM))
ax.grid(False)
ax.grid(True, axis="x")
ax.axvline(100 * bg, color=NEUTRAL, lw=0.9, ls="--")
ax.text(100 * bg + 0.3, len(rows) - 0.35, "ground stops on days\nwithout a program", fontsize=6.3, color=INK, va="bottom")
yy = np.arange(len(rows))
for off, idx, col, mk, lab in ((0.18, 0, AQUA, "s", "New GDP"), (0.0, 1, ORANGE, "o", "Ground stop"),
                               (-0.18, 2, INK, "D", "Either")):
    p = np.array([r[2][idx][0] for r in rows])
    lo = np.array([r[2][idx][1] for r in rows])
    hi = np.array([r[2][idx][2] for r in rows])
    ax.errorbar(100 * p, yy + off, xerr=[100 * (p - lo), 100 * (hi - p)], fmt=mk, color=col, ms=3.4, elinewidth=0.7,
                capsize=0, label=lab)
ax.set_yticks(yy, [f"{lab}  (n = {n})" for lab, n, _ in rows])
for j, (lab, n, r) in enumerate(rows):
    ax.text(30.5, j, f"{r[0][3]} / {r[1][3]} / {r[2][3]}", fontsize=6.3, va="center", color=INK)
ax.text(30.5, len(rows) - 0.35, "GDP / GS / either", fontsize=6.3, va="bottom", color=INK)
ax.set_xlabel("Cancellations followed within 6 h (%)")
ax.set_xlim(0, 30)
ax.set_ylim(-0.6, len(rows) + 0.4)
for sep in (1.5, 5.5):
    ax.axhline(sep, color=GRID, lw=0.6)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.tick_params(labelcolor=INK)
ax.legend(loc="lower right", frameon=False, ncol=1, fontsize=6.5)
save(fig, "fig_reintervention")

# --- Figure 4: forecast information --------------------------------------------------------------
t = pd.read_csv(RES / "attributable_delay_relapse_taf" / "taf_test_predictions.csv")
fig, (c1, c2) = plt.subplots(1, 2, figsize=(W2, 66 * MM), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.35})
c1.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.7, ls="--")
c1.grid(True, axis="both")
for col, lab, colr, mk in [("metar_only_logit", "METAR only", NEUTRAL, "s"), ("metar_taf_logit", "METAR + TAF", BLUE, "o")]:
    q = pd.qcut(t[col], 6, labels=False, duplicates="drop")
    gg = t.assign(b=q).groupby("b").agg(pm=(col, "mean"), k=("y", "sum"), n=("y", "size"))
    w = np.array([wilson(k_, n_) for k_, n_ in zip(gg["k"], gg["n"])])
    bs = np.mean((t[col] - t["y"]) ** 2)
    c1.errorbar(gg["pm"], w[:, 0], yerr=[w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]], fmt=mk + "-", color=colr, ms=4,
                lw=1.1, elinewidth=0.7, capsize=0, label=f"{lab} (Brier {bs:.3f})")
c1.set_xlim(0, 1)
c1.set_ylim(0, 1)
c1.set_aspect("equal")
c1.set_xlabel("Predicted probability (2025 test year)")
c1.set_ylabel("Observed frequency")
c1.legend(loc="upper left", frameon=False)
c1.set_title("a  Reliability of recurrence predictions")
fl = [("TAF: no adverse weather\nin the next 2 h", 57, 227, NEUTRAL), ("TAF: adverse weather\nin the next 2 h", 271, 542, BLUE)]
for i, (lab, k_, n_, colr) in enumerate(fl):
    pr, lo, hi = wilson(k_, n_)
    c2.bar(i, 100 * pr, width=0.55, color=colr, edgecolor="white", linewidth=1)
    c2.errorbar(i, 100 * pr, yerr=[[100 * (pr - lo)], [100 * (hi - pr)]], color=INK, elinewidth=0.8, capsize=0)
    c2.text(i, 100 * hi + 2, f"{100 * pr:.0f}%", ha="center", fontsize=7.5)
c2.set_xticks([0, 1], [f"{l}\n(n = {n})" for l, _, n, _ in fl])
c2.set_ylabel("Adverse weather within 2 h (%)")
c2.set_ylim(0, 65)
c2.set_axisbelow(True)
c2.set_title("b  Recurrence by the TAF in force")
save(fig, "fig_taf")

# --- Figure 5: elapsed time since recovery onset -------------------------------------------------
c = pd.read_csv(RES / "ground_stops_tradeoff" / "tradeoff_curve.csv")
x = c["wait_min"] / 60
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W1, 92 * MM), sharex=True, gridspec_kw={"hspace": 0.38})
for a in (a1, a2):
    a.axvspan(0, 1, color="#f2f2f2", lw=0, zorder=0)
e = pd.read_csv(RES / "extended_analyses" / "elapsed_delay_curve.csv")
e = e[e["t_min"] <= 240]
a1.plot(e["t_min"] / 60, e["positive_excess_h"] / 1000, color=BLUE)
a1.set_ylabel("Delay above baseline\nelapsed since $R$ (10$^3$ h)")
a1.set_ylim(0, 15)
a1.text(0.5, 13.6, "recovery not yet\nconfirmable", ha="center", va="top", fontsize=6.5, color=INK2)
m = c["wait_min"] >= 60
a2.plot(x[m], 100 * c.loc[m, "relapse_2h"], color=ORANGE, marker="o", ms=3)
a2.set_ylabel("Episodes with adverse\nweather within 2 h (%)")
a2.set_ylim(0, 35)
a2.set_xlabel("Time since recovery onset $R$ (h)")
a2.set_xlim(0, 4)
a2.set_xticks(range(5))
a1.set_title("a  Delay elapsed while programs continue", fontsize=7.5)
a2.set_title("b  Adverse weather in the next two hours", fontsize=7.5)
save(fig, "fig_tradeoff")

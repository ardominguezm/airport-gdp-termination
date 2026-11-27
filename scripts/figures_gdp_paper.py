# Figures for the GDP termination paper. Runs in Colab or locally; DATA is injected by the notebook builder.
import base64, gzip, io, json, os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

D = json.loads(gzip.decompress(base64.b64decode(DATA)).decode())
tab = {k: pd.read_csv(io.StringIO(v)) for k, v in D["csv"].items()}
K = D["constants"]
OUT = os.path.abspath("figuras_gdp")
os.makedirs(OUT, exist_ok=True)

# --- style: Elsevier column widths, serif text, recessive axes ----------------------------------
MM = 1 / 25.4
W1, W2 = 90 * MM, 190 * MM
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # validated categorical slots 1-3
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)
    print("guardada", name)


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
    rows = [out[keys[keys <= g].max()] for g in grid]
    S, lo, hi = map(np.array, zip(*rows))
    return 1 - S, 1 - hi, 1 - lo                         # F, F_lo, F_hi


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def boot_ratio(num, den, B=4000, seed=1):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(num), (B, len(num)))
    r = num[i].sum(1) / den[i].sum(1)
    return np.quantile(r, [.025, .975])


# --- Figure 1: the termination trade-off (two aligned panels, one shared time axis) -------------
c = tab["tradeoff"]
x = c["wait_min"] / 60
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W1, 92 * MM), sharex=True, gridspec_kw={"hspace": 0.38})
for a in (a1, a2):
    a.axvspan(0, 1, color="#f2f2f2", lw=0, zorder=0)
a1.plot(x, c["attr_delay_h"] / 1000, color=BLUE)
a1.set_ylabel("Attributable ground\ndelay after $R$ (10$^3$ h)")
a1.set_ylim(0, 15)
a1.text(0.5, 13.6, "recovery not yet\nconfirmable", ha="center", va="top", fontsize=6.5, color=INK2)
m = c["wait_min"] >= 60
a2.plot(x[m], 100 * c.loc[m, "relapse_2h"], color=ORANGE, marker="o", ms=3)
a2.set_ylabel("Bad weather within\n2 h of ending (%)")
a2.set_ylim(0, 35)
a2.set_xlabel("Time since weather recovery $R$ (h)")
a2.set_xlim(0, 4)
a2.set_xticks(range(5))
y1, y3 = [float(c.loc[c.wait_min == w, "attr_delay_h"].iloc[0]) / 1000 for w in (60, 180)]
r1, r3 = [100 * float(c.loc[c.wait_min == w, "relapse_2h"].iloc[0]) for w in (60, 180)]
a1.annotate("", xy=(3, y3), xytext=(3, y1), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7))
a1.text(3.07, (y1 + y3) / 2, f"+{(y3 - y1) * 1000:,.0f} h", va="center", fontsize=7)
a1.plot([1, 3], [y1, y1], color=INK2, lw=0.5, ls=":")
a2.annotate("", xy=(3, r3), xytext=(3, r1), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7))
a2.text(3.07, (r1 + r3) / 2, f"−{r1 - r3:.0f} pp", va="center", fontsize=7)
a2.plot([1, 3], [r1, r1], color=INK2, lw=0.5, ls=":")
a1.set_title("a  Delay incurred while the program continues", fontsize=7.5)
a2.set_title("b  Risk of renewed bad weather if the program ends", fontsize=7.5)
save(fig, "fig_tradeoff")

# --- Figure 2: relapse after recovery (Kaplan-Meier) --------------------------------------------
g = np.arange(0, 361, 5)
fig, (b1, b2) = plt.subplots(1, 2, figsize=(W2, 62 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
for df, col, ls, lab in [(tab["dur_first"], ORANGE, "--", "from the first good observation"),
                         (tab["dur_R60"], BLUE, "-", "from a confirmed recovery ($R$ + 60 min)")]:
    F, lo, hi = km(df["t_min"], df["event"], g)
    b1.fill_between(g / 60, 100 * lo, 100 * hi, step="post", color=col, alpha=0.15, lw=0)
    b1.step(g / 60, 100 * F, where="post", color=col, ls=ls, label=lab)
b1.set_title("a  Origin of the clock")
h_, l_ = b1.get_legend_handles_labels()
b1.legend(h_[::-1], l_[::-1], loc="lower right", frameon=False)
types = [("wind", "Wind", BLUE, "-"), ("thunderstorm", "Thunderstorm", ORANGE, "--"), ("ceiling_vis", "Ceiling/visibility", AQUA, ":")]
for k, lab, col, ls in types:
    df = tab["dur_R60"][tab["dur_R60"]["wx_type"] == k]
    F, _, _ = km(df["t_min"], df["event"], g)
    b2.step(g / 60, 100 * F, where="post", color=col, ls=ls, label=f"{lab} (n = {len(df)})")
b2.set_title("b  By program type, from a confirmed recovery")
b2.legend(loc="lower right", frameon=False)
for a in (b1, b2):
    a.axvline(2, color=NEUTRAL, lw=0.6, ls=":")
    a.set_xlim(0, 6)
    a.set_xticks(range(7))
    a.set_xlabel("Hours since origin")
b1.set_ylabel("Cumulative probability of\nrenewed bad weather (%)")
b1.set_ylim(0, 75)
b1.set_xlim(0, 6)
save(fig, "fig_relapse_survival")

# --- Figure 3: share of attributable delay after recovery, by airport --------------------------
p = tab["placebo"]
p = p[p["interpretable"]]
rows = []
for a_, gg in p.groupby("ctl"):
    lo, hi = boot_ratio(gg["post_attr_min"].to_numpy(), gg["gd_attr_min"].to_numpy())
    rows.append((a_, gg["post_attr_min"].sum() / gg["gd_attr_min"].sum(), lo, hi, len(gg), gg["post_attr_min"].sum() / 60))
r = pd.DataFrame(rows, columns=["apt", "s", "lo", "hi", "n", "h"]).sort_values("s")
lo_all, hi_all = boot_ratio(p["post_attr_min"].to_numpy(), p["gd_attr_min"].to_numpy())
s_all = p["post_attr_min"].sum() / p["gd_attr_min"].sum()
fig, ax = plt.subplots(figsize=(W1, 62 * MM))
ax.grid(False)
ax.grid(True, axis="x")
ax.axvspan(100 * lo_all, 100 * hi_all, color=BLUE, alpha=0.12, lw=0)
ax.axvline(100 * s_all, color=BLUE, lw=0.8)
yy = np.arange(len(r))
ax.errorbar(100 * r["s"], yy, xerr=[100 * (r["s"] - r["lo"]), 100 * (r["hi"] - r["s"])], fmt="o", color=INK,
            ms=4, elinewidth=0.8, capsize=0)
ax.set_yticks(yy, [f"{a_}  (n = {n})" for a_, n in zip(r["apt"], r["n"])])
ax.set_xlabel("Share of attributable ground delay incurred after recovery (%)")
ax.set_xlim(0, 70)
ax.text(100 * s_all + 1, len(r) - 0.4, f"all airports {100 * s_all:.0f}%", color=BLUE, fontsize=7, va="center")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "fig_postR_share_airport")

# --- Figure 4: new restrictions after cancellation ----------------------------------------------
d = tab["reint"]
grp = [("All cancellations", d)]
grp += [(lab, d[d["wx_type"] == k]) for k, lab, _, _ in types]
grp += [("Bad weather returns (METAR)", d[d["metar_relapse"] == True]),  # noqa: E712
        ("No return of bad weather", d[d["metar_relapse"] == False])]  # noqa: E712
rows = []
for lab, gg in grp:
    pr, lo, hi = wilson(int(gg["any_6h"].sum()), len(gg))
    rows.append((lab, pr, lo, hi, len(gg), gg["gs_6h"].mean()))
r = pd.DataFrame(rows, columns=["lab", "p", "lo", "hi", "n", "gs"])[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(W1, 62 * MM))
ax.grid(False)
ax.grid(True, axis="x")
ax.axvline(100 * K["background_gs_6h"], color=NEUTRAL, lw=0.9, ls="--")
ax.text(100 * K["background_gs_6h"] + 0.3, len(r) - 0.05, "ground stops on days without a program", fontsize=6.5, color=INK2, va="bottom")
yy = np.arange(len(r))
ax.errorbar(100 * r["p"], yy, xerr=[100 * (r["p"] - r["lo"]), 100 * (r["hi"] - r["p"])], fmt="o", color=ORANGE,
            ms=4, elinewidth=0.8, capsize=0)
ax.set_yticks(yy, [f"{l}  ({n})" for l, n in zip(r["lab"], r["n"])])
ax.set_xlabel("New GDP or ground stop within 6 h of cancellation (%)")
ax.set_xlim(0, 25)
ax.set_ylim(-0.6, len(r) + 0.2)
for sep in (1.5, 4.5):
    ax.axhline(sep, color=GRID, lw=0.6)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "fig_reintervention")

# --- Figure 5: what the TAF adds ----------------------------------------------------------------
t = tab["taf"]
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
c1.set_title("a  Reliability of relapse predictions")
fl = [("TAF: no bad weather\nin the next 2 h", K["taf_flag0_k"], K["taf_flag0_n"], NEUTRAL),
      ("TAF: bad weather\nin the next 2 h", K["taf_flag1_k"], K["taf_flag1_n"], BLUE)]
for i, (lab, k_, n_, colr) in enumerate(fl):
    pr, lo, hi = wilson(k_, n_)
    c2.bar(i, 100 * pr, width=0.55, color=colr, edgecolor="white", linewidth=1)
    c2.errorbar(i, 100 * pr, yerr=[[100 * (pr - lo)], [100 * (hi - pr)]], color=INK, elinewidth=0.8, capsize=0)
    c2.text(i, 100 * hi + 2, f"{100 * pr:.0f}%", ha="center", fontsize=7.5)
c2.set_xticks([0, 1], [f"{l}\n(n = {n})" for l, _, n, _ in fl])
c2.set_ylabel("Bad weather within 2 h (%)")
c2.set_ylim(0, 65)
c2.set_axisbelow(True)
c2.set_title("b  Relapse by the TAF in force")
save(fig, "fig_taf")

import shutil
shutil.make_archive("figuras_gdp", "zip", OUT)
print("listo:", OUT, "y figuras_gdp.zip")

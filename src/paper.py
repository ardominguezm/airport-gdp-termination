"""Analyses for the empirical GDP-termination paper (placebo, relapse survival, TAF reliability, dataset).

Specified on 24 Nov 2026 before running on the real data (gdp_stopping/README.md, "Paper 1").
Depends only on numpy/pandas/scipy/sklearn/matplotlib and on the episode tables built by gdp.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_PAD_H = 3.0          # flights within +/- 3 h of any GDP at the destination are excluded from the baseline
MIN_CELL = 20             # minimum flights per baseline cell, else fall back to destination x local hour
SURV_HORIZON_MIN = 360
N_BOOT = 2000


# ----------------------------------------------------------------------------- placebo baseline
def _local_hour(ts, dest, tz):
    return ts.dt.tz_convert(tz.get(dest, "UTC")).dt.hour


def baseline_pool(flights, ep_all, metar, tz, pad_h=BASE_PAD_H):
    """Non-GDP comparison flights: same destinations, scheduled arrival at least pad_h away from any GDP
    episode at that destination (all causes), and good destination weather at the scheduled arrival."""
    fl = flights[(flights["cancelled"] == 0) & flights["sched_arr"].notna() & flights["act_dep"].notna()].copy()
    keep = np.ones(len(fl), bool)
    pad = pd.Timedelta(hours=pad_h)
    for dest, g in ep_all[ep_all["start"].notna()].groupby("ctl"):
        m = (fl["dest"] == dest).to_numpy()
        if not m.any():
            continue
        t = fl.loc[m, "sched_arr"].to_numpy()
        lo = (g["start"] - pad).to_numpy()
        hi = (g[["actual_end", "planned_end_at_end"]].max(axis=1) + pad).to_numpy()
        order = np.argsort(lo)
        lo, hi = lo[order], np.maximum.accumulate(hi[order])
        idx = np.searchsorted(lo, t, side="right") - 1
        inside = (idx >= 0) & (t <= hi[np.clip(idx, 0, None)])
        sub = keep[m]
        sub[inside] = False
        keep[m] = sub
    fl = fl[keep]
    out = []
    for dest, g in fl.groupby("dest"):
        obs = metar.get(dest)
        if obs is None:
            continue
        o = obs[["valid", "good"]].copy()
        o["valid"] = o["valid"].astype("datetime64[ns, UTC]")
        g = g.sort_values("sched_arr").copy()
        g["sched_arr"] = g["sched_arr"].astype("datetime64[ns, UTC]")
        g = pd.merge_asof(g, o.sort_values("valid"), left_on="sched_arr", right_on="valid",
                          direction="backward", tolerance=pd.Timedelta(minutes=90))
        g = g[g["good"].astype("boolean").fillna(False).astype(bool)]
        out.append(g.drop(columns=["valid", "good"]))
    return pd.concat(out, ignore_index=True) if out else fl.iloc[0:0]


def _metrics(df):
    g = df["dep_delay"].clip(lower=0)
    nas = np.minimum(df["dep_delay"], df["nas_delay"].fillna(0)).clip(lower=0)
    return g, nas


def baseline_table(pool, tz):
    """Mean non-GDP departure delay by destination x year-month x local hour (fallback: destination x hour)."""
    p = pool.copy()
    p["hour"] = [h for h in _hours(p, tz)]
    p["ym"] = p["sched_arr"].dt.strftime("%Y-%m")
    p["g"], p["g_nas"] = _metrics(p)
    fine = p.groupby(["dest", "ym", "hour"]).agg(n=("g", "size"), b=("g", "mean"), b_nas=("g_nas", "mean")).reset_index()
    coarse = p.groupby(["dest", "hour"]).agg(n_c=("g", "size"), b_c=("g", "mean"), b_nas_c=("g_nas", "mean")).reset_index()
    return fine, coarse


def _hours(df, tz):
    out = pd.Series(index=df.index, dtype=float)
    for dest, idx in df.groupby("dest").groups.items():
        out.loc[idx] = _local_hour(df.loc[idx, "sched_arr"], dest, tz).to_numpy()
    return out.astype(int)


def attach_baseline(f, fine, coarse, tz):
    f = f.copy()
    f["hour"] = _hours(f, tz)
    f["ym"] = f["sched_arr"].dt.strftime("%Y-%m")
    f = f.merge(fine, on=["dest", "ym", "hour"], how="left").merge(coarse, on=["dest", "hour"], how="left")
    use_fine = f["n"].fillna(0) >= MIN_CELL
    f["base"] = np.where(use_fine, f["b"], f["b_c"])
    f["base_nas"] = np.where(use_fine, f["b_nas"], f["b_nas_c"])
    f["base_fine"] = use_fine
    return f


def attributable_stakes(epw, flights, fine, coarse, tz):
    """Per weather episode: observed and baseline-adjusted ground delay, total and after weather recovery R.
    Flight selection is identical to gdp.delay_stakes."""
    fl = flights[flights["cancelled"] == 0]
    rows = []
    for e in epw[epw["weather"] & epw["start"].notna()].to_dict("records"):
        f = fl[(fl["dest"] == e["ctl"]) & (fl["sched_arr"] >= e["start"]) &
               (fl["sched_arr"] <= e["planned_end_at_end"]) & (fl["act_dep"] <= e["actual_end"])]
        interp = bool(pd.notna(e.get("R")) and e.get("bad_at_start") == True)  # noqa: E712
        r = {"ctl": e["ctl"], "start": e["start"], "wx_type": e["wx_type"], "interpretable": interp, "n_flights": len(f)}
        if len(f):
            f = attach_baseline(f, fine, coarse, tz)
            g, gn = _metrics(f)
            post = (f["act_dep"] >= e["R"]).to_numpy() if (pd.notna(e.get("R")) and e["actual_end"] > e["R"]) \
                else np.zeros(len(f), bool)
            base, base_n = f["base"].fillna(0).to_numpy(), f["base_nas"].fillna(0).to_numpy()
            g, gn = g.to_numpy(), gn.to_numpy()
            r.update({"gd_min": g.sum(), "gd_attr_min": (g - base).sum(),
                      "post_min": g[post].sum(), "post_attr_min": (g[post] - base[post]).sum(),
                      "nas_min": gn.sum(), "nas_attr_min": (gn - base_n).sum(),
                      "post_nas_min": gn[post].sum(), "post_nas_attr_min": (gn[post] - base_n[post]).sum(),
                      "n_post": int(post.sum()), "share_fine_cells": float(f["base_fine"].mean()),
                      "base_mean_min": float(base.mean())})
        rows.append(r)
    return pd.DataFrame(rows).fillna({c: 0.0 for c in ["gd_min", "gd_attr_min", "post_min", "post_attr_min", "nas_min",
                                                        "nas_attr_min", "post_nas_min", "post_nas_attr_min", "n_post"]})


def _ratio_ci(num, den, n_boot=N_BOOT, seed=11):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    r = num[idx].sum(1) / np.where(den[idx].sum(1) == 0, np.nan, den[idx].sum(1))
    return [float(np.nanquantile(r, .025)), float(np.nanquantile(r, .975))]


def _sum_ci(x, n_boot=N_BOOT, seed=13):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    s = x[rng.integers(0, len(x), (n_boot, len(x)))].sum(1)
    return [float(np.quantile(s, .025)), float(np.quantile(s, .975))]


# Decision rule fixed before the run (README, "Paper 1"): the post-recovery claim is retained if the
# baseline-adjusted post-R share of baseline-adjusted GDP ground delay is >= 10 % with a positive lower CI.
PLACEBO_MIN_SHARE = 0.10


def placebo_summary(att):
    st = att[att["interpretable"]]
    out = {"episodes": int(len(st)), "flights": int(st["n_flights"].sum()), "flights_post_R": int(st["n_post"].sum())}
    for tag, a, b, c, d in [("dep", "gd_min", "gd_attr_min", "post_min", "post_attr_min"),
                            ("nas", "nas_min", "nas_attr_min", "post_nas_min", "post_nas_attr_min")]:
        out[tag] = {"ground_delay_h": float(st[a].sum() / 60), "ground_delay_attr_h": float(st[b].sum() / 60),
                    "post_R_h": float(st[c].sum() / 60), "post_R_attr_h": float(st[d].sum() / 60),
                    "post_R_attr_h_ci": [v / 60 for v in _sum_ci(st[d])],
                    "share_raw": float(st[c].sum() / st[a].sum()) if st[a].sum() > 0 else None,
                    "share_attr": float(st[d].sum() / st[b].sum()) if st[b].sum() > 0 else None,
                    "share_attr_ci": _ratio_ci(st[d], st[b]),
                    "baseline_absorbs_post_R": float(1 - st[d].sum() / st[c].sum()) if st[c].sum() > 0 else None}
    out["by_airport"] = {k: {"post_R_attr_h": float(g["post_attr_min"].sum() / 60),
                             "share_attr": float(g["post_attr_min"].sum() / g["gd_attr_min"].sum()) if g["gd_attr_min"].sum() > 0 else None}
                         for k, g in st.groupby("ctl")}
    out["by_type"] = {k: {"post_R_attr_h": float(g["post_attr_min"].sum() / 60),
                          "share_attr": float(g["post_attr_min"].sum() / g["gd_attr_min"].sum()) if g["gd_attr_min"].sum() > 0 else None}
                      for k, g in st.groupby("wx_type")}
    lo = out["dep"]["share_attr_ci"][0]
    out["criterion_min_share"] = PLACEBO_MIN_SHARE
    out["post_R_claim_retained"] = bool(out["dep"]["share_attr"] is not None and out["dep"]["share_attr"] >= PLACEBO_MIN_SHARE and lo > 0)
    return out


# ----------------------------------------------------------------------------- relapse survival
def relapse_durations(epw, metar, origin="R", horizon_min=SURV_HORIZON_MIN):
    """Time to the first bad observation after the origin, right-censored at the horizon or the last observation.
    origin="R": R + 60 min (end of the sustained-recovery window, as in gdp.relapse_after(skip=60));
    origin="tau1": first good observation (the k = 1 rule)."""
    rows = []
    w = epw[epw["weather"] & epw["start"].notna() & epw["bad_at_start"].astype("boolean").fillna(False).astype(bool)]
    col = "R" if origin == "R" else "tau1"
    for e in w[w[col].notna()].to_dict("records"):
        obs = metar.get(e["ctl"])
        if obs is None:
            continue
        good = obs[e.get("state", "good")] if e.get("state", "good") in obs else obs["good"]
        t0 = e[col] + (pd.Timedelta(minutes=60) if origin == "R" else pd.Timedelta(0))
        m = (obs["valid"] > t0) & (obs["valid"] <= t0 + pd.Timedelta(minutes=horizon_min))
        o, gd = obs.loc[m, "valid"], good[m].astype(bool)
        if o.empty:
            continue
        bad = o[~gd.to_numpy()]
        if len(bad):
            rows.append({"ctl": e["ctl"], "wx_type": e["wx_type"], "year": e["start"].year,
                         "t_min": (bad.iloc[0] - t0).total_seconds() / 60, "event": 1})
        else:
            rows.append({"ctl": e["ctl"], "wx_type": e["wx_type"], "year": e["start"].year,
                         "t_min": min((o.iloc[-1] - t0).total_seconds() / 60, horizon_min), "event": 0})
    return pd.DataFrame(rows)


def kaplan_meier(t, d):
    """KM survival with Greenwood 95 % CI (log-log). Returns DataFrame t, S, lo, hi, at_risk."""
    t, d = np.asarray(t, float), np.asarray(d, int)
    times = np.unique(t[d == 1])
    S, var, rows = 1.0, 0.0, [(0.0, 1.0, 1.0, 1.0, len(t))]
    for u in times:
        n = int((t >= u).sum())
        k = int(((t == u) & (d == 1)).sum())
        if n == 0:
            break
        S *= 1 - k / n
        var += k / (n * (n - k)) if n > k else 0.0
        if 0 < S < 1:
            se = np.sqrt(var) / abs(np.log(S))
            lo, hi = S ** np.exp(1.96 * se), S ** np.exp(-1.96 * se)
        else:
            lo = hi = S
        rows.append((u, S, lo, hi, n))
    if len(t) and t.max() > rows[-1][0]:          # extend the step to the end of follow-up
        rows.append((float(t.max()),) + rows[-1][1:4] + (int((t >= t.max()).sum()),))
    return pd.DataFrame(rows, columns=["t", "S", "lo", "hi", "at_risk"])


def km_at(km, t):
    r = km[km["t"] <= t].iloc[-1]
    return {"F": float(1 - r["S"]), "F_lo": float(1 - r["hi"]), "F_hi": float(1 - r["lo"])}


def logrank(t, d, g):
    """Multi-group log-rank test. Returns chi2, df, p."""
    from scipy.stats import chi2
    t, d, g = np.asarray(t, float), np.asarray(d, int), np.asarray(g)
    groups = np.unique(g)
    if len(groups) < 2:
        return {"chi2": None, "df": 0, "p": None}
    O, E = np.zeros(len(groups)), np.zeros(len(groups))
    V = np.zeros((len(groups), len(groups)))
    for u in np.unique(t[d == 1]):
        at = t >= u
        n = at.sum()
        dk = ((t == u) & (d == 1)).sum()
        nk = np.array([(at & (g == x)).sum() for x in groups])
        ok = np.array([((t == u) & (d == 1) & (g == x)).sum() for x in groups])
        O += ok
        E += dk * nk / n
        if n > 1:
            V += dk * (n - dk) / (n - 1) * (np.diag(nk / n) - np.outer(nk, nk) / n ** 2)
    diff = (O - E)[:-1]
    stat = float(diff @ np.linalg.pinv(V[:-1, :-1]) @ diff)
    df = len(groups) - 1
    return {"chi2": stat, "df": df, "p": float(chi2.sf(stat, df))}


def survival_summary(dur, by):
    out = {"n": int(len(dur)), "events": int(dur["event"].sum())}
    km = kaplan_meier(dur["t_min"], dur["event"])
    out["F_120"], out["F_360"] = km_at(km, 120), km_at(km, 360)
    out["groups"] = {}
    for k, g in dur.groupby(by):
        if len(g) < 15:
            continue
        kg = kaplan_meier(g["t_min"], g["event"])
        out["groups"][str(k)] = {"n": int(len(g)), "F_60": km_at(kg, 60), "F_120": km_at(kg, 120), "F_360": km_at(kg, 360)}
    big = dur.groupby(by).filter(lambda x: len(x) >= 15)
    out["logrank"] = logrank(big["t_min"], big["event"], big[by])
    return out


# ----------------------------------------------------------------------------- TAF reliability
def relapse_predictions(ev, taf_features, test_year=2025):
    """Out-of-time test predictions for the same models and split as gdp.relapse_model / q4_prime."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    base = ["z", "dz_1h", "z_min_3h", "n_bad_3h", "ts_3h", "hours_since_start", "hour_local", "month"]
    ctx = ["hours_since_start", "hour_local", "month"]
    variants = {"metar_only": base, "metar_taf": base + list(taf_features), "taf_only": ctx + list(taf_features)}
    y = ev["relapse"].astype(int).to_numpy()
    tr, te = (ev["year"] < test_year).to_numpy(), (ev["year"] == test_year).to_numpy()
    preds = pd.DataFrame({"y": y[te], "ctl": ev.loc[te, "ctl"].to_numpy(), "wx_type": ev.loc[te, "wx_type"].to_numpy()})
    for name, cols in variants.items():
        X = ev[cols].astype(float).copy()
        X["sin_h"], X["cos_h"] = np.sin(2 * np.pi * X["hour_local"] / 24), np.cos(2 * np.pi * X["hour_local"] / 24)
        X = pd.concat([X.drop(columns=["hour_local", "month"]), pd.get_dummies(ev["wx_type"], prefix="wx", dtype=float),
                       pd.get_dummies(ev["ctl"], prefix="apt", dtype=float)], axis=1).fillna(0.0)
        for mname, mdl in [("logit", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                           ("gbm", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300))]:
            mdl.fit(X[tr], y[tr])
            preds[f"{name}_{mname}"] = mdl.predict_proba(X[te])[:, 1]
    preds["climatology"] = float(y[tr].mean())
    return preds


def reliability(y, p, n_bins=8):
    """Quantile-binned reliability table, Brier score, expected calibration error."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    tab = pd.DataFrame({"y": y, "p": p, "bin": b}).groupby("bin").agg(n=("y", "size"), p_mean=("p", "mean"), y_rate=("y", "mean"))
    se = np.sqrt(tab["y_rate"] * (1 - tab["y_rate"]) / tab["n"])
    tab["lo"], tab["hi"] = (tab["y_rate"] - 1.96 * se).clip(0, 1), (tab["y_rate"] + 1.96 * se).clip(0, 1)
    ece = float((tab["n"] * (tab["p_mean"] - tab["y_rate"]).abs()).sum() / tab["n"].sum())
    return tab.reset_index(), float(np.mean((p - y) ** 2)), ece


def taf_reliability_summary(preds):
    y = preds["y"].to_numpy()
    bs_clim = float(np.mean((preds["climatology"] - y) ** 2))
    out = {"n_test": int(len(y)), "base_rate_test": float(y.mean()), "brier_climatology": bs_clim, "models": {}}
    for c in [c for c in preds.columns if c.endswith(("_logit", "_gbm"))]:
        _, bs, ece = reliability(y, preds[c])
        out["models"][c] = {"brier": bs, "bss_vs_climatology": float(1 - bs / bs_clim), "ece": ece}
    return out


# ----------------------------------------------------------------------------- public dataset
PUBLIC_COLS = {
    "ctl": "Airport (FAA identifier) under the GDP",
    "issue_utc": "UTC time of the first implementing advisory",
    "start": "UTC program start (first advisory period start)",
    "initial_end": "UTC planned end in the first advisory",
    "planned_end_at_end": "UTC planned end in the last program advisory before termination",
    "actual_end": "UTC cancellation time (GDP CNX PERIOD start) or planned end if the program expired",
    "outcome": "cnx (cancelled), expired, open_at_end, cnx_orphan",
    "condition": "Impacting condition text from the advisory",
    "wx_type": "thunderstorm, ceiling_vis, wind, other (parsed from the condition)",
    "weather": "True if the condition is weather",
    "n_updates": "Number of revision/extension advisories",
    "n_ext": "Number of extensions of the planned end",
    "n_red": "Number of reductions of the planned end",
    "first_rate": "Program rate in the first advisory (arrivals per hour)",
    "slack_h": "Planned end minus actual end (h); 0 for expired programs",
    "early": "Cancelled at least 1 h before the planned end",
    "duration_h": "Actual end minus start (h)",
    "bad_at_start": "Bad weather (by type) within 1 h of the start in METAR (+ station ring for storms)",
    "R": "UTC first sustained (60 min) good-weather observation after the start",
    "lag_h": "Actual end minus R (h)",
    "relapse_R": "Bad observation within 2 h after the 60-min recovery window (1/0)",
    "n_flights": "Inbound BTS flights scheduled within the program and departed before its end",
    "gd_min": "Ground (departure) delay of those flights, min, clipped at 0",
    "gd_attr_min": "Same, minus the non-GDP baseline (destination x month x local hour)",
    "post_min": "Ground delay of flights that departed after R",
    "post_attr_min": "Same, minus the non-GDP baseline",
}


def public_dataset(epw, att):
    cols = [c for c in PUBLIC_COLS if c in epw.columns]
    d = epw[epw["start"].notna()][cols].merge(
        att[["ctl", "start", "n_flights", "gd_min", "gd_attr_min", "post_min", "post_attr_min"]], on=["ctl", "start"], how="left")
    return d.sort_values(["ctl", "start"]).reset_index(drop=True)


def data_dictionary_md():
    lines = ["# GDP episodes 2023-2025 (8 US airports): data dictionary", "",
             "Reconstructed from public FAA ATCSCC advisories (fly.faa.gov), IEM METAR/TAF and BTS on-time data.", "",
             "| Column | Description |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in PUBLIC_COLS.items()]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- figures
def figure_survival(dur_R, dur_tau, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for a, (title, df, by) in zip(ax, [("By airport (origin: R + 60 min)", dur_R, "ctl"),
                                       ("By GDP type (origin: R + 60 min)", dur_R, "wx_type"),
                                       ("Origin: R + 60 min vs first good observation", None, None)]):
        if df is not None:
            for k, g in df.groupby(by):
                if len(g) < 15:
                    continue
                km = kaplan_meier(g["t_min"], g["event"])
                a.step(km["t"] / 60, 1 - km["S"], where="post", label=f"{k} (n={len(g)})")
        else:
            for lab, d in [("R + 60 min", dur_R), ("first good obs.", dur_tau)]:
                km = kaplan_meier(d["t_min"], d["event"])
                a.step(km["t"] / 60, 1 - km["S"], where="post", label=f"{lab} (n={len(d)})")
                a.fill_between(km["t"] / 60, 1 - km["hi"], 1 - km["lo"], step="post", alpha=.15)
        a.set_title(title, fontsize=10)
        a.set_xlabel("hours since origin")
        a.axvline(2, color="grey", lw=.6, ls=":")
        a.legend(fontsize=7)
    ax[0].set_ylabel("cumulative share relapsed")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_reliability(preds, path, cols=("metar_only_gbm", "metar_taf_gbm", "taf_only_gbm")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="grey", lw=.8, ls="--")
    for c in cols:
        tab, bs, _ = reliability(preds["y"], preds[c])
        ax.errorbar(tab["p_mean"], tab["y_rate"], yerr=[tab["y_rate"] - tab["lo"], tab["hi"] - tab["y_rate"]],
                    marker="o", ms=4, capsize=2, lw=1, label=f"{c.replace('_gbm', '')} (Brier {bs:.3f})")
    ax.set_xlabel("predicted relapse probability (test 2025)")
    ax.set_ylabel("observed relapse frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================================= notebook 27
# Specified on 25 Nov 2026 before running (README, "Paper 1, notebook 27").
import re as _re
from datetime import datetime as _dt, timedelta as _td, timezone as _tz

REINT_HORIZONS_H = (2, 6)
WAIT_GRID_MIN = tuple(range(0, 241, 15))


def is_gs_title(title):
    t = str(title).upper()
    return ("GROUND STOP" in t or _re.search(r"\bGS\b", t) is not None) and "PROPOSED" not in t


def parse_gs(text_html, title="", fac="", adv_day=None, html_text=None):
    """Minimal ground-stop advisory record: control element, signature (issue) time, cancel flag, condition."""
    text = html_text(text_html) if html_text else text_html
    rec = {"title": title, "fac": fac}
    m = _re.search(r"SIGNATURE:\s*(\d{2})/(\d{2})/(\d{2})\s+(\d{2}):(\d{2})", text)
    if m:
        yy, mo, dd, hh, mi = map(int, m.groups())
        rec["sig_utc"] = _dt(2000 + yy, mo, dd, hh, mi, tzinfo=_tz.utc)
    else:
        rec["sig_utc"] = None
    m = _re.search(r"CTL ELEMENT:\s*([A-Z0-9]+)", text)
    rec["ctl"] = m.group(1) if m else (str(fac).split("/")[0] if fac else None)
    t = str(title).upper()
    rec["gs_cnx"] = bool("CNX" in t or "CANCEL" in t or _re.search(r"\bGS CNX|GROUND STOP CNX|CNX PERIOD", text.upper()))
    m = _re.search(r"IMPACTING CONDITION:[ \t]*([^\n]*)", text)
    rec["condition"] = (m.group(1).strip() or None) if m else None
    return rec


def reintervention(epw, gs, metar, horizons_h=REINT_HORIZONS_H, relapse_h=6):
    """For each cancelled weather GDP: was there a new GDP or a ground stop (issue time) at the same airport within
    h hours of the cancellation, and did the METAR show bad weather (by type) within relapse_h hours?"""
    w = epw[epw["weather"] & (epw["outcome"] == "cnx") & epw["start"].notna()].sort_values(["ctl", "start"]).copy()
    allg = epw[epw["start"].notna()].sort_values(["ctl", "start"])
    gs = gs[(~gs["gs_cnx"]) & gs["sig_utc"].notna()].copy()
    gs["sig_utc"] = pd.to_datetime(gs["sig_utc"], utc=True)
    rows = []
    for e in w.to_dict("records"):
        t0 = e["actual_end"]
        nxt = allg[(allg["ctl"] == e["ctl"]) & (allg["start"] > t0)]["start"]
        gdp_next_h = (nxt.min() - t0).total_seconds() / 3600 if len(nxt) else np.inf
        g = gs[(gs["ctl"] == e["ctl"]) & (gs["sig_utc"] > t0)]["sig_utc"]
        gs_next_h = (g.min() - t0).total_seconds() / 3600 if len(g) else np.inf
        r = {"ctl": e["ctl"], "start": e["start"], "actual_end": t0, "wx_type": e["wx_type"], "early": e["early"],
             "gdp_next_h": gdp_next_h, "gs_next_h": gs_next_h}
        obs = metar.get(e["ctl"])
        if obs is not None:
            col = e.get("state", "good") if e.get("state", "good") in obs else "good"
            m = (obs["valid"] > t0) & (obs["valid"] <= t0 + pd.Timedelta(hours=relapse_h))
            gd = obs.loc[m, col].astype("boolean")
            r["metar_relapse"] = bool((~gd.fillna(True)).any()) if m.any() else np.nan
            bad = obs.loc[m & ~obs[col].astype("boolean").fillna(True).astype(bool), "valid"]
            r["metar_relapse_h"] = (bad.min() - t0).total_seconds() / 3600 if len(bad) else np.inf
        rows.append(r)
    d = pd.DataFrame(rows)
    for h in horizons_h:
        d[f"gdp_{h}h"] = d["gdp_next_h"] <= h
        d[f"gs_{h}h"] = d["gs_next_h"] <= h
        d[f"any_{h}h"] = d[f"gdp_{h}h"] | d[f"gs_{h}h"]
    return d


def gs_background(gs, epw, tz, horizon_h=6, seed=5, n_per_airport=400):
    """Background ground-stop rate: random 6-h windows starting at the same local hours as the cancellations, on
    days with no GDP at that airport."""
    rng = np.random.default_rng(seed)
    gs = gs[(~gs["gs_cnx"]) & gs["sig_utc"].notna()]
    out = {}
    w = epw[epw["weather"] & (epw["outcome"] == "cnx") & epw["start"].notna()]
    days_all = pd.date_range(epw["start"].min().normalize(), epw["start"].max().normalize(), freq="D")
    for a, g in w.groupby("ctl"):
        z = tz.get(a, "UTC")
        gdp_days = set(epw.loc[epw["ctl"] == a, "start"].dt.tz_convert(z).dt.date)
        cand = [d for d in days_all.tz_convert(z) if d.date() not in gdp_days] if days_all.tz is not None else \
            [d for d in days_all.tz_localize("UTC").tz_convert(z) if d.date() not in gdp_days]
        hours = g["actual_end"].dt.tz_convert(z).dt.hour.to_numpy()
        if not cand or not len(hours):
            continue
        ga = pd.to_datetime(gs.loc[gs["ctl"] == a, "sig_utc"], utc=True).dt.tz_convert(None).sort_values().to_numpy()
        hits = []
        for _ in range(n_per_airport):
            d = cand[rng.integers(len(cand))]
            t0 = (d.normalize() + pd.Timedelta(hours=int(hours[rng.integers(len(hours))]))).tz_convert("UTC")
            t0 = t0.tz_localize(None).to_datetime64()
            t1 = t0 + np.timedelta64(horizon_h, "h")
            i = np.searchsorted(ga, t0, side="right") if len(ga) else 0
            hits.append(bool(len(ga) and i < len(ga) and ga[i] <= t1))
        out[a] = float(np.mean(hits))
    return out


def reintervention_summary(d, background):
    def rate(x, c):
        return {"n": int(len(x)), "rate": float(x[c].mean()) if len(x) else None}
    out = {"n_cancelled_weather_gdp": int(len(d))}
    for h in REINT_HORIZONS_H:
        out[f"{h}h"] = {k: float(d[f"{k}_{h}h"].mean()) for k in ("gdp", "gs", "any")}
    out["any_6h_by_type"] = {k: rate(g, "any_6h") for k, g in d.groupby("wx_type")}
    out["any_6h_by_airport"] = {k: rate(g, "any_6h") for k, g in d.groupby("ctl")}
    m = d[d["metar_relapse"].notna()]
    out["any_6h_given_metar_relapse"] = rate(m[m["metar_relapse"].astype(bool)], "any_6h")
    out["any_6h_given_no_metar_relapse"] = rate(m[~m["metar_relapse"].astype(bool)], "any_6h")
    out["metar_relapse_6h_after_cancel"] = float(m["metar_relapse"].astype(bool).mean()) if len(m) else None
    out["background_gs_6h_window_by_airport"] = background
    bg = np.mean(list(background.values())) if background else None
    out["background_gs_6h_mean"] = float(bg) if bg is not None else None
    return out


def tradeoff_curve(epw, flights, fine, coarse, tz, metar, waits=WAIT_GRID_MIN, relapse_min=120):
    """For each waiting time w after R (interpretable weather episodes): baseline-adjusted ground delay incurred by
    flights departing in [R, min(R + w, actual_end)], and the 2-h relapse risk for an ending at R + w among episodes
    whose weather stayed good over [R, R + w]."""
    fl = flights[flights["cancelled"] == 0]
    w = epw[epw["weather"] & epw["start"].notna() & epw["R"].notna() &
            epw["bad_at_start"].astype("boolean").fillna(False).astype(bool)]
    acc = np.zeros(len(waits))
    at_risk = np.zeros(len(waits))
    relapses = np.zeros(len(waits))
    still_on = np.zeros(len(waits))
    lags = []
    for e in w.to_dict("records"):
        R, end = e["R"], e["actual_end"]
        lags.append((end - R).total_seconds() / 60)
        f = fl[(fl["dest"] == e["ctl"]) & (fl["sched_arr"] >= e["start"]) & (fl["sched_arr"] <= e["planned_end_at_end"]) &
               (fl["act_dep"] <= end) & (fl["act_dep"] >= R)]
        if len(f):
            f = attach_baseline(f, fine, coarse, tz)
            g = f["dep_delay"].clip(lower=0).to_numpy() - f["base"].fillna(0).to_numpy()
            tdep = ((f["act_dep"] - R).dt.total_seconds() / 60).to_numpy()
        else:
            g, tdep = np.array([]), np.array([])
        obs = metar.get(e["ctl"])
        col = e.get("state", "good")
        if obs is not None and col not in obs:
            col = "good"
        for i, wm in enumerate(waits):
            acc[i] += g[tdep <= wm].sum() if len(g) else 0.0
            still_on[i] += (R + pd.Timedelta(minutes=wm)) < end
            if obs is None:
                continue
            t1 = R + pd.Timedelta(minutes=wm)
            seg = obs[(obs["valid"] >= R) & (obs["valid"] <= t1)]
            if len(seg) and not seg[col].astype("boolean").fillna(True).all():
                continue
            nxt = obs[(obs["valid"] > t1) & (obs["valid"] <= t1 + pd.Timedelta(minutes=relapse_min))]
            if nxt.empty:
                continue
            at_risk[i] += 1
            relapses[i] += (~nxt[col].astype("boolean").fillna(True)).any()
    lags = np.array(lags)
    return pd.DataFrame({"wait_min": waits, "attr_delay_h": acc / 60, "share_of_post_R_attr": acc / acc[-1] if acc[-1] else np.nan,
                         "episodes_still_active": still_on, "at_risk": at_risk,
                         "relapse_2h": np.where(at_risk > 0, relapses / np.maximum(at_risk, 1), np.nan)}), \
        {"median_lag_min": float(np.median(lags)), "q25_lag_min": float(np.quantile(lags, .25)),
         "q75_lag_min": float(np.quantile(lags, .75)), "n_episodes": int(len(lags))}


def figure_tradeoff(curve, lag, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = curve["wait_min"] / 60
    ax.plot(x, curve["attr_delay_h"] / 1000, color="#1f4e79", lw=2, label="GDP-attributable ground delay incurred after R")
    ax.set_xlabel("time since weather recovery R (h)")
    ax.set_ylabel("cumulative attributable ground delay (thousand h)", color="#1f4e79")
    ax2 = ax.twinx()
    ax2.plot(x, curve["relapse_2h"], color="#b03a2e", lw=2, ls="--", label="2-h relapse risk if ended at this time")
    ax2.set_ylabel("2-h relapse risk", color="#b03a2e")
    ax2.set_ylim(0, max(0.6, float(np.nanmax(curve["relapse_2h"])) + 0.05))
    ax.axvspan(0, 1, color="#f2d7d5", alpha=.5, lw=0)
    ax.text(0.5, ax.get_ylim()[1] * 0.55, "R not yet\nconfirmable\n(60-min window)", fontsize=7, ha="center")
    ax.axvspan(max(lag["q25_lag_min"], 0) / 60, lag["q75_lag_min"] / 60, color="grey", alpha=.15, lw=0)
    ax.axvline(lag["median_lag_min"] / 60, color="grey", lw=1)
    ax.text(lag["median_lag_min"] / 60, ax.get_ylim()[1] * 0.97, " actual cancellation\n (median, IQR)", fontsize=7, va="top")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================================= notebook 06
def waiting_after_confirmation(epw, flights, fine, coarse, tz, confirm_min=60):
    """Per interpretable weather episode: how much of the program flights' departure delay elapsed after
    recovery onset R and after confirmation C = R + confirm_min.

    For a flight with scheduled departure s, actual departure a (a <= program end) and delay d = max(a - s, 0),
    the delay that elapsed after time T is max(0, a - max(s, T)), at most d. The attributable version subtracts the
    flight's non-GDP baseline b from that amount (floored at zero), i.e. it assumes ordinary delay is incurred last,
    which makes it a lower bound."""
    fl = flights[flights["cancelled"] == 0]
    w = epw[epw["weather"] & epw["start"].notna() & epw["R"].notna() &
            epw["bad_at_start"].astype("boolean").fillna(False).astype(bool)]
    rows = []
    for e in w.to_dict("records"):
        f = fl[(fl["dest"] == e["ctl"]) & (fl["sched_arr"] >= e["start"]) & (fl["sched_arr"] <= e["planned_end_at_end"]) &
               (fl["act_dep"] <= e["actual_end"])]
        r = {"ctl": e["ctl"], "start": e["start"], "wx_type": e["wx_type"], "n_flights": len(f),
             "active_at_C": bool(e["actual_end"] > e["R"] + pd.Timedelta(minutes=confirm_min))}
        if len(f):
            f = attach_baseline(f, fine, coarse, tz)
            d = f["dep_delay"].clip(lower=0).to_numpy()
            b = f["base"].fillna(0).to_numpy()
            a = f["act_dep"]
            s = f["sched_dep"]
            out = {}
            for tag, T in (("R", e["R"]), ("C", e["R"] + pd.Timedelta(minutes=confirm_min))):
                el = ((a - np.maximum(s, T)).dt.total_seconds() / 60).clip(lower=0).to_numpy()
                el = np.minimum(el, d)
                out[f"elapsed_after_{tag}_min"] = el.sum()
                out[f"elapsed_after_{tag}_attr_min"] = np.maximum(el - b, 0).sum()
                out[f"n_flights_waiting_after_{tag}"] = int((el > 0).sum())
            dep_after_C = (a >= e["R"] + pd.Timedelta(minutes=confirm_min)).to_numpy()
            out.update({"gd_min": d.sum(), "gd_attr_min": (d - b).sum(),
                        "full_delay_departing_after_C_min": d[dep_after_C].sum(),
                        "full_delay_departing_after_C_attr_min": (d[dep_after_C] - b[dep_after_C]).sum()})
            r.update(out)
        rows.append(r)
    return pd.DataFrame(rows).fillna(0)


def waiting_summary(wt, B=2000, seed=11):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(wt), (B, len(wt)))

    def ratio(num, den):
        n, dd = wt[num].to_numpy(), wt[den].to_numpy()
        r = n[i].sum(1) / dd[i].sum(1)
        return {"pct": round(100 * n.sum() / dd.sum(), 1),
                "ci": [round(100 * float(np.quantile(r, q)), 1) for q in (0.025, 0.975)]}

    def total(col):
        x = wt[col].to_numpy()
        s = x[i].sum(1) / 60
        return {"h": round(x.sum() / 60), "ci": [round(float(np.quantile(s, q))) for q in (0.025, 0.975)]}

    out = {"episodes": int(len(wt)), "flights": int(wt["n_flights"].sum()),
           "total_delay_h": round(wt["gd_min"].sum() / 60), "total_attr_delay_h": round(wt["gd_attr_min"].sum() / 60)}
    for tag in ("R", "C"):
        out[f"after_{tag}"] = {
            "elapsed_h": total(f"elapsed_after_{tag}_min"),
            "elapsed_attr_h": total(f"elapsed_after_{tag}_attr_min"),
            "share_of_total_delay": ratio(f"elapsed_after_{tag}_min", "gd_min"),
            "share_attr_of_total_attr": ratio(f"elapsed_after_{tag}_attr_min", "gd_attr_min"),
            "flights_waiting": int(wt[f"n_flights_waiting_after_{tag}"].sum())}
    out["full_delay_departing_after_C"] = {"attr_h": round(wt["full_delay_departing_after_C_attr_min"].sum() / 60),
                                           "share_attr": ratio("full_delay_departing_after_C_attr_min", "gd_attr_min")}
    act = wt[wt["active_at_C"]]
    out["programs_active_at_C"] = {"n": int(len(act)), "elapsed_after_C_h": round(act["elapsed_after_C_min"].sum() / 60),
                                   "elapsed_after_C_attr_h": round(act["elapsed_after_C_attr_min"].sum() / 60),
                                   "median_per_program_h": round(float((act["elapsed_after_C_min"] / 60).median()), 1)}
    out["by_airport_attr_share_after_C"] = {a: round(100 * g["elapsed_after_C_attr_min"].sum() / g["gd_attr_min"].sum(), 1)
                                            for a, g in wt.groupby("ctl") if g["gd_attr_min"].sum() > 0}
    out["by_type_attr_share_after_C"] = {a: round(100 * g["elapsed_after_C_attr_min"].sum() / g["gd_attr_min"].sum(), 1)
                                         for a, g in wt.groupby("wx_type") if g["gd_attr_min"].sum() > 0}
    return out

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
            rows.append({"ctl": e["ctl"], "wx_type": e["wx_type"], "year": e["start"].year, "start": e["start"],
                         "t_min": (bad.iloc[0] - t0).total_seconds() / 60, "event": 1})
        else:
            rows.append({"ctl": e["ctl"], "wx_type": e["wx_type"], "year": e["start"].year, "start": e["start"],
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


# ============================================================================= notebook 07
# Extended flight records, flight-to-program assignment, consistent delay shares, alternative baseline,
# concentration, same-population cancellation outcomes, program status model, temporal validation and
# the counts behind the tables and figures. Definitions recorded in docs/analysis_log.md (notebook 07).

BTS_EXTRA = {"Reporting_Airline": "carrier", "Tail_Number": "tail", "Distance": "distance_mi", "DayOfWeek": "dow",
             "TaxiOut": "taxi_out", "CarrierDelay": "carrier_delay", "WeatherDelay": "weather_delay",
             "SecurityDelay": "security_delay", "LateAircraftDelay": "late_aircraft_delay"}
SHARE_B = 2000
SHARE_SEED = 11
CONC_DROP = (0.01, 0.05, 0.10)
CONT_HORIZONS_H = (2, 4, 6)
NM_PER_MI = 0.868976


def read_bts_ext(path, dests):
    """BTS on-time records for flights to `dests`, with the columns of gdp.read_bts plus carrier, tail number,
    distance, day of week, taxi-out time and the delay-cause fields. Missing optional columns are left as NaN."""
    import re
    import zipfile
    import gdp
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    with zipfile.ZipFile(path) as z:
        member = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(member) as f:
            header = pd.read_csv(f, nrows=0, encoding="utf-8-sig").columns
        lut = {norm(c): c for c in header}
        want = list(gdp.BTS_COLS) + list(BTS_EXTRA)
        use = {lut[norm(c)]: c for c in want if norm(c) in lut}
        missing = [c for c in gdp.BTS_COLS if c not in use.values()]
        if missing:
            raise ValueError(f"missing BTS columns: {missing}")
        with z.open(member) as f:
            df = pd.read_csv(f, usecols=list(use), dtype=str, encoding="utf-8-sig").rename(columns=use)
    df = df[df["Dest"].isin(dests)].reset_index(drop=True)
    for c in BTS_EXTRA:
        if c not in df:
            df[c] = np.nan
    out = []
    for dest, g in df.groupby("Dest", sort=False):
        base = gdp.flights_utc(g)
        if base.empty:
            continue
        base = base.reset_index(drop=True)
        ext = g.reset_index(drop=True)
        for c, new in BTS_EXTRA.items():
            base[new] = ext[c].to_numpy() if c in ("Reporting_Airline", "Tail_Number") else \
                pd.to_numeric(ext[c], errors="coerce").to_numpy()
        out.append(base)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def scope_from_advisory(text):
    """Departure scope of a GDP advisory: included facilities and, when stated, a distance limit in nautical miles."""
    import re
    t = str(text).upper()
    fac = None
    m = re.search(r"DEP(?:ARTURE)?\s+FACILITIES\s+INCLUDED:\s*([^\n]*)", t)
    if m:
        fac = m.group(1).strip()
    scope = None
    m = re.search(r"DEP(?:ARTURE)?\s+SCOPE:\s*([^\n]*)", t)
    if m:
        scope = m.group(1).strip()
    nm = None
    m = re.fullmatch(r"\(?(\d{3,4})\)?\s*(?:NM)?", scope or "")
    if m:  # distance-based scope: the DEP SCOPE line holds only a distance in nautical miles
        nm = float(m.group(1))
    for line in (fac or "", scope or ""):
        m = re.search(r"(\d{3,4})\s*NM\b", line)
        if nm is None and m:
            nm = float(m.group(1))
            break
    if nm is None:
        m = re.search(r"DISTANCE[^\n]{0,20}?(\d{3,4})\s*NM\b", t)
        if m:
            nm = float(m.group(1))
    return {"scope_facilities": fac, "scope_text": scope, "scope_nm": nm}


def episode_scopes(ep, adv, adv_dir, html_text):
    """Scope of the first program advisory of each episode (matched on airport and signature time)."""
    from pathlib import Path
    a = adv[~adv["kind"].isin(["cnx", "proposed"])].copy()
    a["sig_utc"] = pd.to_datetime(a["sig_utc"], utc=True)
    rows = []
    for e in ep[ep["issue_utc"].notna()].to_dict("records"):
        m = a[(a["ctl"] == e["ctl"]) & (a["sig_utc"] == e["issue_utc"])]
        rec = {"ctl": e["ctl"], "start": e["start"], "scope_facilities": None, "scope_text": None, "scope_nm": np.nan}
        if len(m):
            r = m.iloc[0]
            p = Path(adv_dir) / f"{pd.Timestamp(r['day']):%Y%m%d}_{int(r['advn']):03d}.html"
            if p.exists():
                rec.update(scope_from_advisory(html_text(p.read_text(errors="replace"))))
        rows.append(rec)
    return pd.DataFrame(rows)


def assign_program_flights(epw, flights, scopes=None):
    """One row per (episode, flight) for weather programs. A flight belongs to a program when it was scheduled to
    arrive within [start, planned end] and was not cancelled. Flags: departed after the program ended, departed
    before the program was issued (airborne at implementation), outside a stated distance scope, and assigned to an
    earlier overlapping program (kept only in the earliest one)."""
    fl = flights[(flights["cancelled"] == 0) & flights["sched_arr"].notna() & flights["act_dep"].notna()]
    w = epw[epw["weather"] & epw["start"].notna()].sort_values(["ctl", "start"]).reset_index(drop=True)
    if scopes is not None and len(scopes):
        w = w.merge(scopes[["ctl", "start", "scope_nm"]], on=["ctl", "start"], how="left")
    else:
        w["scope_nm"] = np.nan
    w["interpretable"] = w["R"].notna() & w["bad_at_start"].astype("boolean").fillna(False).astype(bool)
    parts = []
    for eid, e in enumerate(w.to_dict("records")):
        m = (fl["dest"] == e["ctl"]) & (fl["sched_arr"] >= e["start"]) & (fl["sched_arr"] <= e["planned_end_at_end"])
        f = fl[m]
        if f.empty:
            continue
        g = pd.DataFrame({"eid": eid, "fid": f.index.to_numpy()})
        g["after_end"] = (f["act_dep"] > e["actual_end"]).to_numpy()
        issue = e.get("issue_utc") if pd.notna(e.get("issue_utc")) else e["start"]
        g["airborne_at_issue"] = (f["act_dep"] < issue).to_numpy()
        if pd.notna(e.get("scope_nm")) and "distance_mi" in f:
            g["out_of_scope"] = (f["distance_mi"] * NM_PER_MI > e["scope_nm"]).fillna(False).to_numpy()
        else:
            g["out_of_scope"] = False
        parts.append(g)
    pf = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["eid", "fid", "after_end", "airborne_at_issue", "out_of_scope"])
    first = pf.groupby("fid")["eid"].transform("min")
    pf["duplicate"] = pf["eid"] != first
    return w, pf


def _flight_frame(w, pf, flights, fine, coarse, tz, taxi_med=None):
    f = flights.loc[pf["fid"]].reset_index(drop=True)
    f = attach_baseline(f, fine, coarse, tz)
    for c in ("eid", "after_end", "airborne_at_issue", "out_of_scope", "duplicate"):
        f[c] = pf[c].to_numpy()
    e = w.loc[f["eid"]].reset_index(drop=True)
    f["end"] = e["actual_end"]
    f["R"] = e["R"]
    f["b"] = f["base"].fillna(0).to_numpy()
    f["b_nas"] = f["base_nas"].fillna(0).to_numpy()
    if taxi_med is not None and "taxi_out" in f:
        key = f["origin"].astype(str) + "|" + f["sched_dep"].dt.strftime("%Y-%m")
        med = key.map(taxi_med)
        f["rwy_shift"] = (f["taxi_out"] - med).to_numpy()
    return f


def delay_measures(f, T, end_col="end", shift=None):
    """Per-flight quantities for one reference time T (array or scalar, UTC). Delay is counted up to the program end:
    d_P = max(0, min(a, end) - s); elapsed after T: max(0, min(a, end) - max(s, T)). With `shift`, the actual
    departure is moved by that many minutes (runway proxy: actual minus typical taxi-out)."""
    s = f["sched_dep"]
    a = f["act_dep"] if shift is None else f["act_dep"] + pd.to_timedelta(np.nan_to_num(shift), unit="m")
    end = f[end_col]
    a_p = a.where(a <= end, end)
    dP = ((a_p - s).dt.total_seconds() / 60).clip(lower=0).to_numpy()
    T = pd.Series(pd.to_datetime(T, utc=True), index=f.index) if not np.isscalar(T) else pd.Series(T, index=f.index)
    start_el = s.where(s >= T, T)
    el = ((a_p - start_el).dt.total_seconds() / 60).clip(lower=0).to_numpy()
    el = np.minimum(el, dP)
    return dP, el


def _boot_idx(n, B=SHARE_B, seed=SHARE_SEED):
    return np.random.default_rng(seed).integers(0, n, (B, n))


def _share(num_e, den_e, idx):
    num_e, den_e = np.asarray(num_e, float), np.asarray(den_e, float)
    r = num_e[idx].sum(1) / den_e[idx].sum(1)
    return {"pct": float(100 * num_e.sum() / den_e.sum()) if den_e.sum() else None,
            "ci": [float(100 * np.quantile(r, q)) for q in (0.025, 0.975)]}


def episode_delay_table(w, f, confirm_min=60, mask=None, shift=None, b_col="b"):
    """Per-episode sums for one flight set (mask) and one baseline column."""
    g = f if mask is None else f[mask]
    g = g[g["eid"].isin(w.index[w["interpretable"]])].copy()
    if shift is not None:
        shift = np.asarray(pd.Series(shift, index=f.index).loc[g.index], float)
    R = g["R"]
    C = R + pd.Timedelta(minutes=confirm_min)
    dP, elR = delay_measures(g, R, shift=shift)
    _, elC = delay_measures(g, C, shift=shift)
    b = g[b_col].to_numpy()
    a = g["act_dep"] if shift is None else g["act_dep"] + pd.to_timedelta(np.nan_to_num(shift), unit="m")
    depR = (a >= R).to_numpy() & (a <= g["end"]).to_numpy()
    g = g.assign(dP=dP, elR=elR, elC=elC,
                 net=dP - b, pos=np.maximum(dP - b, 0),
                 elR_adj=np.maximum(elR - b, 0), elC_adj=np.maximum(elC - b, 0),
                 depR_net=np.where(depR, dP - b, 0.0), depR_pos=np.where(depR, np.maximum(dP - b, 0), 0.0),
                 depR_obs=np.where(depR, dP, 0.0), n_elC=(elC > 0).astype(int), n_elR=(elR > 0).astype(int),
                 n_depR=depR.astype(int))
    cols = ["dP", "elR", "elC", "net", "pos", "elR_adj", "elC_adj", "depR_net", "depR_pos", "depR_obs",
            "n_elC", "n_elR", "n_depR"]
    t = g.groupby("eid")[cols].sum()
    t["n_flights"] = g.groupby("eid").size()
    t = t.reindex(w.index[w["interpretable"]]).fillna(0)
    return t


def share_block(t):
    """Observed share, current net-excess ratio and positive-excess share for the three timing measures."""
    idx = _boot_idx(len(t))
    out = {"episodes": int(len(t)), "flights": int(t["n_flights"].sum()),
           "total_delay_h": float(t["dP"].sum() / 60), "net_excess_h": float(t["net"].sum() / 60),
           "positive_excess_h": float(t["pos"].sum() / 60)}
    for tag, obs, adj, n in (("departing_from_R", "depR_obs", None, "n_depR"), ("elapsed_after_R", "elR", "elR_adj", "n_elR"),
                             ("elapsed_after_C", "elC", "elC_adj", "n_elC")):
        blk = {"flights": int(t[n].sum()), "episodes": int((t[n] > 0).sum()),
               "observed_h": float(t[obs].sum() / 60), "share_observed": _share(t[obs], t["dP"], idx)}
        if tag == "departing_from_R":
            blk["share_net_excess"] = _share(t["depR_net"], t["net"], idx)
            blk["share_positive_excess"] = _share(t["depR_pos"], t["pos"], idx)
            blk["positive_excess_h"] = float(t["depR_pos"].sum() / 60)
        else:
            blk["ratio_to_net_excess"] = _share(t[adj], t["net"], idx)
            blk["share_positive_excess"] = _share(t[adj], t["pos"], idx)
            blk["positive_excess_h"] = float(t[adj].sum() / 60)
            s = t[adj].to_numpy()[idx].sum(1) / 60
            blk["positive_excess_h_ci"] = [float(np.quantile(s, q)) for q in (0.025, 0.975)]
        out[tag] = blk
    return out


def flight_set_masks(f):
    clean = ~f["airborne_at_issue"] & ~f["duplicate"] & ~f["out_of_scope"]
    return {"original_selection": ~f["after_end"],
            "main": clean,
            "main_departed_by_end": clean & ~f["after_end"]}


def delay_share_suite(w, f, extra_baselines=(), shift_col="rwy_shift"):
    """All delay-share blocks: flight-set variants, NAS-limited variant, runway proxy and alternative baselines."""
    masks = flight_set_masks(f)
    out = {"flight_sets": {}, "counts": {
        "assigned_flights": int(len(f)), "departed_after_end": int(f["after_end"].sum()),
        "airborne_at_issue": int(f["airborne_at_issue"].sum()), "duplicates": int(f["duplicate"].sum()),
        "out_of_distance_scope": int(f["out_of_scope"].sum())}}
    for name, m in masks.items():
        out["flight_sets"][name] = share_block(episode_delay_table(w, f, mask=m))
    m = masks["main"]
    if shift_col in f and f[shift_col].notna().any():
        out["runway_proxy"] = share_block(episode_delay_table(w, f, mask=m & f[shift_col].notna(), shift=f[shift_col]))
    for bcol in extra_baselines:
        out[f"baseline_{bcol}"] = share_block(episode_delay_table(w, f, mask=m, b_col=bcol))
    return out


def nas_diagnostics(f, mask):
    g = f[mask]
    dep = g["dep_delay"].clip(lower=0)
    has_cause = g["nas_delay"].notna() | (g["arr_delay"] >= 15)
    return {"flights": int(len(g)), "with_departure_delay": int((dep > 0).sum()),
            "delayed_without_cause_fields": int(((dep > 0) & ~has_cause).sum()),
            "delayed_15_plus_arriving_under_15": int(((dep >= 15) & (g["arr_delay"] < 15)).sum()),
            "share_of_departure_delay_on_flights_without_cause_fields": float(dep[~has_cause].sum() / dep.sum()) if dep.sum() else None}


# ----------------------------------------------------------------------------- alternative baseline
def baseline_features(df, tz):
    X = pd.DataFrame(index=df.index)
    X["hour"] = _hours(df, tz).astype(float)
    X["dow"] = pd.to_numeric(df.get("dow"), errors="coerce") if "dow" in df else df["sched_arr"].dt.dayofweek + 1.0
    X["month"] = df["sched_arr"].dt.month.astype(float)
    X["year"] = df["sched_arr"].dt.year.astype(float)
    X["block_min"] = (df["sched_arr"] - df["sched_dep"]).dt.total_seconds() / 60
    X["distance_mi"] = pd.to_numeric(df["distance_mi"], errors="coerce") if "distance_mi" in df else np.nan
    for c in ("dest", "origin", "carrier"):
        X[c] = df[c].astype(str) if c in df else "NA"
    return X


def _encode_cats(X, cats, levels=None, max_levels=250):
    X = X.copy()
    levels = levels or {}
    for c in cats:
        if c not in levels:
            vc = X[c].value_counts()
            levels[c] = list(vc.index[:max_levels])
        lut = {v: i for i, v in enumerate(levels[c])}
        X[c] = X[c].map(lut).fillna(len(levels[c])).astype(float)
    return X, levels


def fit_baseline_gbm(pool, tz, seed=7, max_iter=400, n_folds=5):
    """Gradient-boosted regression of truncated departure delay on destination, origin, carrier, local hour, day of
    week, month, year, scheduled block time and distance, fitted on the comparison flights. Returns the fitted model,
    the category levels and an out-of-fold comparison with the cell-mean baseline (folds by calendar week)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    cats = ["dest", "origin", "carrier"]
    y = pool["dep_delay"].clip(lower=0).to_numpy(float)
    X0 = baseline_features(pool, tz)
    X, levels = _encode_cats(X0, cats)
    mk = lambda: HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=63,
                                               min_samples_leaf=200, categorical_features=[X.columns.get_loc(c) for c in cats],
                                               random_state=seed)
    week = pool["sched_arr"].dt.tz_convert(None).dt.to_period("W").astype(str)
    fold = pd.Series(pd.factorize(week)[0] % n_folds, index=pool.index).to_numpy()
    p_gbm, p_cell = np.zeros(len(y)), np.zeros(len(y))
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        m = mk().fit(X[tr], y[tr])
        p_gbm[te] = m.predict(X[te])
        fine, coarse = baseline_table(pool[tr], tz)
        pc = attach_baseline(pool[te], fine, coarse, tz)
        p_cell[te] = pc["base"].fillna(np.nanmean(y[tr])).to_numpy()
    def stats(p):
        return {"mae": float(np.mean(np.abs(y - p))), "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
                "r2": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))}
    model = mk().fit(X, y)
    return model, levels, {"n_pool": int(len(y)), "folds": n_folds, "cell_mean": stats(p_cell), "gbm": stats(p_gbm)}


def predict_baseline_gbm(model, levels, f, tz):
    X, _ = _encode_cats(baseline_features(f, tz), ["dest", "origin", "carrier"], levels=levels)
    return np.clip(model.predict(X), 0, None)


# ----------------------------------------------------------------------------- concentration
def concentration(w, t, adj_col="elC_adj", den_col="pos", drops=CONC_DROP):
    """How much of the positive-excess delay after confirmation is carried by the largest episodes."""
    x = t[adj_col].to_numpy(float)
    den = t[den_col].to_numpy(float)
    order = np.argsort(-x)
    cum = np.cumsum(x[order]) / x.sum() if x.sum() else np.zeros(len(x))
    out = {"episodes": int(len(x)), "episodes_with_delay_after_C": int((x > 0).sum()),
           "episodes_for_50pct": int(np.searchsorted(cum, 0.5) + 1), "episodes_for_80pct": int(np.searchsorted(cum, 0.8) + 1),
           "share_top_10pct_episodes": float(cum[max(int(np.ceil(0.1 * len(x))) - 1, 0)]) if len(x) else None,
           "pooled_share_pct": float(100 * x.sum() / den.sum()), "drop_top": {}}
    for q in drops:
        k = int(np.ceil(q * len(x)))
        keep = np.ones(len(x), bool)
        keep[order[:k]] = False
        out["drop_top"][f"{int(q * 100)}pct"] = {"dropped": k, "share_pct": float(100 * x[keep].sum() / den[keep].sum())}
    per = np.where(den > 0, x / np.where(den > 0, den, 1), np.nan)
    out["episode_share_mean_pct"] = float(100 * np.nanmean(per))
    out["episode_share_quantiles_pct"] = {str(q): float(100 * np.nanquantile(per, q)) for q in (0.25, 0.5, 0.75, 0.9)}
    out["episode_delay_after_C_h_quantiles"] = {str(q): float(np.quantile(x, q) / 60) for q in (0.5, 0.75, 0.9, 0.99)}
    return out


def top_episode_profile(w, t, adj_col="elC_adj", top_q=0.10, tz=None):
    """Characteristics of the top episodes by delay after confirmation versus the rest."""
    e = w.loc[t.index].copy()
    e["x_h"] = t[adj_col].to_numpy() / 60
    k = int(np.ceil(top_q * len(e)))
    e["top"] = False
    e.loc[e["x_h"].nlargest(k).index, "top"] = True
    e["lag_after_C_h"] = (e["actual_end"] - e["R"]).dt.total_seconds() / 3600 - 1
    e["n_flights"] = t["n_flights"].to_numpy()
    if tz is not None:
        e["hour_C_local"] = [((r + pd.Timedelta(minutes=60)).tz_convert(tz.get(a, "UTC")).hour)
                             for r, a in zip(e["R"], e["ctl"])]
    e["season"] = e["start"].dt.month.map(lambda m: "summer" if m in (6, 7, 8) else "winter" if m in (12, 1, 2)
                                          else "spring" if m in (3, 4, 5) else "autumn")
    num = ["x_h", "duration_h", "slack_h", "lag_after_C_h", "n_flights"] + (["hour_C_local"] if tz is not None else [])
    prof = {"k_top": k, "numeric_median": {g: {c: float(e.loc[e["top"] == (g == "top"), c].median()) for c in num}
                                            for g in ("top", "rest")}}
    for c in ("ctl", "wx_type", "season"):
        prof[c] = {g: e.loc[e["top"] == (g == "top"), c].value_counts(normalize=True).round(3).to_dict() for g in ("top", "rest")}
    prof["relapse_R_rate"] = {g: float(e.loc[e["top"] == (g == "top"), "relapse_R"].mean()) for g in ("top", "rest")}
    return prof, e[["ctl", "start", "wx_type", "x_h", "top", "duration_h", "slack_h", "lag_after_C_h", "n_flights", "season"]]


# ----------------------------------------------------------------------------- cancellation outcomes, one population
def cancellation_contingency(epw, rein, metar, horizons_h=CONT_HORIZONS_H):
    """For each cancelled weather program: weather state at cancellation (last observation in the previous 90 min),
    adverse weather within h hours (split into persistence, i.e. adverse at cancellation, and reappearance, i.e.
    favorable at cancellation and adverse later), and a new GDP or ground stop within h hours."""
    w = epw[epw["weather"] & (epw["outcome"] == "cnx") & epw["start"].notna()]
    w = w.merge(rein[["ctl", "start", "gdp_next_h", "gs_next_h"]], on=["ctl", "start"], how="inner")
    rows = []
    for e in w.to_dict("records"):
        obs = metar.get(e["ctl"])
        if obs is None:
            continue
        col = e.get("state", "good") if e.get("state", "good") in obs else "good"
        t0 = e["actual_end"]
        prev = obs[(obs["valid"] <= t0) & (obs["valid"] > t0 - pd.Timedelta(minutes=90))]
        g0 = prev[col].astype("boolean").iloc[-1] if len(prev) else pd.NA
        r = {"ctl": e["ctl"], "start": e["start"], "wx_type": e["wx_type"],
             "favorable_at_cancellation": None if pd.isna(g0) else bool(g0)}
        for h in horizons_h:
            m = (obs["valid"] > t0) & (obs["valid"] <= t0 + pd.Timedelta(hours=h))
            gd = obs.loc[m, col].astype("boolean")
            r[f"adverse_{h}h"] = bool((~gd.fillna(True)).any()) if m.any() else None
            r[f"restriction_{h}h"] = bool(min(e["gdp_next_h"], e["gs_next_h"]) <= h)
            r[f"gdp_{h}h"] = bool(e["gdp_next_h"] <= h)
            r[f"gs_{h}h"] = bool(e["gs_next_h"] <= h)
        rows.append(r)
    return pd.DataFrame(rows)


def contingency_summary(c, horizons_h=CONT_HORIZONS_H):
    from scipy.stats import fisher_exact
    out = {"n": int(len(c)), "favorable_at_cancellation": int(c["favorable_at_cancellation"].fillna(False).sum()),
           "adverse_at_cancellation": int((c["favorable_at_cancellation"] == False).sum()),  # noqa: E712
           "state_unknown": int(c["favorable_at_cancellation"].isna().sum())}
    for h in horizons_h:
        d = c[c[f"adverse_{h}h"].notna()].copy()
        adv = d[f"adverse_{h}h"].astype(bool)
        res = d[f"restriction_{h}h"].astype(bool)
        tab = pd.crosstab(adv, res).reindex(index=[False, True], columns=[False, True], fill_value=0)
        orr, p = fisher_exact(tab.to_numpy())
        cls = np.where(d["favorable_at_cancellation"] == False, "persistent",  # noqa: E712
                       np.where(adv, "reappearing", "none"))
        cls = np.where(d["favorable_at_cancellation"].isna(), "unknown", cls)
        by = {k: {"n": int((cls == k).sum()), "restriction": int(res[cls == k].sum()),
                  "rate": float(res[cls == k].mean()) if (cls == k).any() else None,
                  "gdp": int(d.loc[cls == k, f"gdp_{h}h"].sum()), "ground_stop": int(d.loc[cls == k, f"gs_{h}h"].sum())}
              for k in ("persistent", "reappearing", "none", "unknown")}
        out[f"{h}h"] = {"n": int(len(d)),
                        "table_adverse_x_restriction": {f"adverse={a}": {f"restriction={b}": int(tab.loc[a, b]) for b in (False, True)}
                                                        for a in (False, True)},
                        "restriction_given_adverse": float(res[adv].mean()) if adv.any() else None,
                        "restriction_given_no_adverse": float(res[~adv].mean()) if (~adv).any() else None,
                        "adverse_given_restriction": float(adv[res].mean()) if res.any() else None,
                        "fisher_odds_ratio": float(orr), "fisher_p": float(p), "by_weather_class": by}
    return out


# ----------------------------------------------------------------------------- program status at confirmation
def status_model_data(epw, metar, taf_groups, tz, confirm_min=60):
    """One row per interpretable episode with known 2-h outcome after confirmation: program status at confirmation,
    airport, type, season, local hour, METAR state and TAF features at confirmation."""
    import gdp
    w = epw[epw["weather"] & epw["start"].notna() & epw["R"].notna() &
            epw["bad_at_start"].astype("boolean").fillna(False).astype(bool) & epw["relapse_R"].notna()]
    rows = []
    for e in w.to_dict("records"):
        C = e["R"] + pd.Timedelta(minutes=confirm_min)
        obs = metar.get(e["ctl"])
        col = e.get("state", "good")
        r = {"ctl": e["ctl"], "start": e["start"], "wx_type": e["wx_type"], "relapse": int(e["relapse_R"]),
             "active_at_C": int(e["actual_end"] > C), "month": C.month,
             "hour_C_local": C.tz_convert(tz.get(e["ctl"], "UTC")).hour, "day": C.strftime("%Y-%m-%d"),
             "year": C.year}
        if obs is not None:
            o = obs.assign(good=obs[col] if col in obs else obs["good"])
            r.update(gdp.state_features(o, C, e["start"]))
        g = taf_groups.get(e["ctl"]) if taf_groups else None
        r.update(gdp.taf_features(g, C) if g is not None else {k: np.nan for k in gdp.TAF_FEATURES})
        rows.append(r)
    d = pd.DataFrame(rows)
    d["season"] = d["month"].map(lambda m: "summer" if m in (6, 7, 8) else "winter" if m in (12, 1, 2)
                                 else "spring" if m in (3, 4, 5) else "autumn")
    d["taf_missing"] = d["taf_bad_2h"].isna().astype(int)
    for c in ("taf_bad_2h", "taf_tempo_bad_2h"):
        d[c] = d[c].fillna(0.0)
    d["taf_z_min_2h"] = d["taf_z_min_2h"].fillna(d["taf_z_min_2h"].median())
    return d


def status_models(d):
    """Nested logistic regressions of the 2-h outcome on program status at confirmation, with standard errors
    clustered by calendar day. Odds ratios for status, likelihood-ratio test of status given the other terms.
    Terms without variation in the sample are dropped."""
    import statsmodels.formula.api as smf
    from scipy.stats import chi2
    dd = d.dropna(subset=["z", "n_bad_3h", "ts_3h", "dz_1h"]).copy()
    dd["sin_h"], dd["cos_h"] = np.sin(2 * np.pi * dd["hour_C_local"] / 24), np.cos(2 * np.pi * dd["hour_C_local"] / 24)
    ok = lambda c: dd[c].nunique() > 1
    cat = lambda cols: [f"C({c})" for c in cols if ok(c)]
    num = lambda cols: [c for c in cols if ok(c)]
    specs = {"unadjusted": [],
             "airport_type_season": cat(["ctl", "wx_type", "season"]),
             "plus_weather_taf": cat(["ctl", "wx_type", "season"]) + num(["z", "n_bad_3h", "ts_3h", "dz_1h", "taf_bad_2h",
                                                                          "taf_tempo_bad_2h", "taf_z_min_2h", "taf_missing",
                                                                          "sin_h", "cos_h"])}
    out = {"n": int(len(dd)), "events": int(dd["relapse"].sum()),
           "rate_active": float(dd.loc[dd["active_at_C"] == 1, "relapse"].mean()),
           "rate_ended": float(dd.loc[dd["active_at_C"] == 0, "relapse"].mean()), "models": {}}
    groups = pd.factorize(dd["day"])[0]
    for name, terms in specs.items():
        f = "relapse ~ " + " + ".join(["active_at_C"] + terms)
        try:
            m = smf.logit(f, data=dd).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
            b, se = m.params["active_at_C"], m.bse["active_at_C"]
            r = {"terms": terms, "odds_ratio": float(np.exp(b)), "or_ci": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
                 "p_cluster": float(m.pvalues["active_at_C"]), "pseudo_r2": float(m.prsquared)}
            if terms:
                m0 = smf.logit("relapse ~ " + " + ".join(terms), data=dd).fit(disp=0, maxiter=200)
                lr = 2 * (m.llf - m0.llf)
                r["lr_stat"], r["lr_p"] = float(lr), float(chi2.sf(lr, 1))
        except Exception as exc:  # separation or singular design in small samples
            r = {"terms": terms, "error": f"{type(exc).__name__}: {exc}"}
        out["models"][name] = r
    return out


# ----------------------------------------------------------------------------- temporal validation of TAF models
def relapse_predictions_years(ev, taf_features, train_years, test_year):
    """As relapse_predictions, with explicit training years (hyperparameters unchanged)."""
    sub = ev[ev["year"].isin(list(train_years) + [test_year])].reset_index(drop=True)
    sub = sub.assign(year=np.where(sub["year"] == test_year, 9999, 0))
    return relapse_predictions(sub, taf_features, test_year=9999)


def taf_validation_summary(preds, B=SHARE_B, seed=2026):
    from sklearn.metrics import roc_auc_score
    y = preds["y"].to_numpy()
    rng = np.random.default_rng(seed)
    out = {"n_test": int(len(y)), "base_rate_test": float(y.mean()), "base_rate_train": float(preds["climatology"].iloc[0]),
           **{k: v for k, v in taf_reliability_summary(preds).items() if k in ("brier_climatology", "models")}}
    for model in ("logit", "gbm"):
        p0, p1 = preds[f"metar_only_{model}"].to_numpy(), preds[f"metar_taf_{model}"].to_numpy()
        a0, a1 = roc_auc_score(y, p0), roc_auc_score(y, p1)
        d = []
        for _ in range(B):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                continue
            d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
        out[f"auc_{model}"] = {"metar_only": float(a0), "metar_taf": float(a1), "difference": float(a1 - a0),
                               "difference_ci": [float(np.quantile(d, q)) for q in (0.025, 0.975)]}
    return out


# ----------------------------------------------------------------------------- counts behind tables and figures
def table1_counts(epw):
    w = epw[epw["weather"] & epw["start"].notna()].copy()
    w["interpretable"] = w["R"].notna() & w["bad_at_start"].astype("boolean").fillna(False).astype(bool)
    rows = {}
    for a, g in list(w.groupby("ctl")) + [("All", w)]:
        n = len(g)
        rows[a] = {"programs": int(n), **{f"pct_{k}": float(100 * (g["wx_type"] == k).mean())
                                          for k in ("thunderstorm", "ceiling_vis", "wind", "other")},
                   "adverse_near_start": int(g["bad_at_start"].astype("boolean").fillna(False).sum()),
                   "sustained_recovery": int(g["interpretable"].sum()),
                   "pct_in_main_analysis": float(100 * g["interpretable"].mean())}
    return rows


def km_risk_table(dur, by=None, times=tuple(range(0, 361, 60))):
    """Numbers at risk, cumulative events and cumulative censored at each time, overall or by group."""
    def one(g):
        t, d = g["t_min"].to_numpy(float), g["event"].to_numpy(int)
        km = kaplan_meier(t, d)
        rows = []
        for u in times:
            r = km[km["t"] <= u].iloc[-1]
            rows.append({"t_min": u, "at_risk": int((t >= u).sum()) if u > 0 else int(len(t)),
                         "events": int(((t <= u) & (d == 1)).sum()), "censored": int(((t <= u) & (d == 0)).sum()),
                         "F": float(1 - r["S"]), "F_lo": float(1 - r["hi"]), "F_hi": float(1 - r["lo"])})
        return rows
    if by is None:
        return {"all": one(dur)}
    return {str(k): one(g) for k, g in dur.groupby(by) if len(g) >= 15}


def reintervention_counts(d, horizons_h=(2, 6)):
    out = {}
    for key, g in [("all", d)] + [(f"type={k}", x) for k, x in d.groupby("wx_type")] + \
                  [(f"airport={k}", x) for k, x in d.groupby("ctl")]:
        r = {"n": int(len(g))}
        for h in horizons_h:
            r[f"{h}h"] = {"gdp": int(g[f"gdp_{h}h"].sum()), "ground_stop": int(g[f"gs_{h}h"].sum()),
                          "either": int(g[f"any_{h}h"].sum())}
        out[key] = r
    m = d[d["metar_relapse"].notna()]
    for lab, x in (("adverse_weather_within_6h", m[m["metar_relapse"].astype(bool)]),
                   ("no_adverse_weather_within_6h", m[~m["metar_relapse"].astype(bool)])):
        out[lab] = {"n": int(len(x)), "6h": {"gdp": int(x["gdp_6h"].sum()), "ground_stop": int(x["gs_6h"].sum()),
                                             "either": int(x["any_6h"].sum())}}
    return out


def airport_shares(t, w, num, den, B=SHARE_B, seed=SHARE_SEED):
    """Per-airport share with an episode bootstrap within each airport (same B as the pooled intervals)."""
    e = w.loc[t.index]
    out = {}
    for a in sorted(e["ctl"].unique()):
        m = (e["ctl"] == a).to_numpy()
        tt = t[m]
        idx = _boot_idx(len(tt), B, seed)
        out[a] = {"n": int(m.sum()), **_share(tt[num], tt[den], idx)}
    out["pooled"] = {"n": int(len(t)), **_share(t[num], t[den], _boot_idx(len(t), B, seed))}
    return out


# ============================================================================= notebook 08
def elapsed_delay_curve(w, f, mask=None, grid_min=tuple(range(0, 1441, 15)), b_col="b"):
    """Cumulative delay that elapsed between recovery onset R and R + t, summed over interpretable episodes.
    Waiting is counted up to the program end. For the adjusted curve the usual delay b is assigned to the latest
    minutes of each flight's counted waiting, so the excess interval is [S, min(D, E) - b]; at large t the curve
    reaches the delay elapsed after R (positive excess), and the part beyond t = 60 min is the delay elapsed after C."""
    g = f if mask is None else f[mask]
    g = g[g["eid"].isin(w.index[w["interpretable"]])]
    S, D, E, R = g["sched_dep"], g["act_dep"], g["end"], g["R"]
    stop = D.where(D <= E, E)
    stop_adj = stop - pd.to_timedelta(g[b_col].to_numpy(), unit="m")
    begin = S.where(S >= R, R)
    rows = []
    for t in grid_min:
        cut = R + pd.Timedelta(minutes=int(t))
        obs = ((stop.where(stop <= cut, cut) - begin).dt.total_seconds() / 60).clip(lower=0)
        adj = ((stop_adj.where(stop_adj <= cut, cut) - begin).dt.total_seconds() / 60).clip(lower=0)
        active = int(((w["actual_end"] > w["R"] + pd.Timedelta(minutes=int(t))) & w["interpretable"]).sum())
        rows.append({"t_min": int(t), "observed_h": float(obs.sum() / 60), "positive_excess_h": float(adj.sum() / 60),
                     "programs_active": active})
    return pd.DataFrame(rows)


# ============================================================================= notebook 09
# Delay counted from program issue, eligibility timing, predictions restricted to active programs and
# confidence intervals from a bootstrap that resamples calendar days. Definitions in docs/analysis_log.md.
DAY_TZ = "America/New_York"


def day_of(ts):
    """Calendar day (Eastern time) used as the resampling cluster."""
    return pd.to_datetime(ts, utc=True).dt.tz_convert(DAY_TZ).dt.strftime("%Y-%m-%d")


def cluster_index(clusters, B=SHARE_B, seed=SHARE_SEED):
    """For each bootstrap replicate, the row indices obtained by resampling clusters with replacement."""
    codes, uniq = pd.factorize(pd.Series(clusters).astype(str))
    rows = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([rows[k] for k in pick])


def cluster_ratio_ci(num, den, clusters, B=SHARE_B, seed=SHARE_SEED, scale=100.0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    r = [num[i].sum() / den[i].sum() for i in cluster_index(clusters, B, seed) if den[i].sum() > 0]
    return {"est": float(scale * num.sum() / den.sum()), "ci": [float(scale * np.quantile(r, q)) for q in (0.025, 0.975)],
            "clusters": int(pd.Series(clusters).nunique())}


def cluster_km_ci(dur, at_min=120, B=SHARE_B, seed=SHARE_SEED):
    t, d = dur["t_min"].to_numpy(float), dur["event"].to_numpy(int)
    def F(idx):
        km = kaplan_meier(t[idx], d[idx])
        return float(1 - km.loc[km["t"] <= at_min, "S"].iloc[-1])
    cl = day_of(dur["start"])
    r = [F(i) for i in cluster_index(cl, B, seed)]
    return {"est": 100 * F(np.arange(len(t))), "ci": [float(100 * np.quantile(r, q)) for q in (0.025, 0.975)],
            "clusters": int(cl.nunique())}


def cluster_auc_diff(y, p0, p1, clusters, B=SHARE_B, seed=2026):
    from sklearn.metrics import roc_auc_score
    y, p0, p1 = map(np.asarray, (y, p0, p1))
    r = []
    for i in cluster_index(clusters, B, seed):
        if y[i].min() != y[i].max():
            r.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    return {"diff": float(roc_auc_score(y, p1) - roc_auc_score(y, p0)),
            "ci": [float(np.quantile(r, q)) for q in (0.025, 0.975)], "clusters": int(pd.Series(clusters).nunique())}


def eligibility_timing(rows, epw, metar, t_col):
    """For each row (ctl, start, prediction time in t_col): whether an adverse observation in the eligibility
    window [start - 1 h, start + 1 h] occurred at or before the prediction time."""
    st = epw[["ctl", "start", "state"]] if "state" in epw else epw[["ctl", "start"]].assign(state="good")
    r = rows.merge(st, on=["ctl", "start"], how="left")
    out = []
    for e in r.to_dict("records"):
        obs = metar.get(e["ctl"])
        col = e.get("state") if isinstance(e.get("state"), str) and e.get("state") in obs else "good"
        m = (obs["valid"] >= e["start"] - pd.Timedelta(hours=1)) & (obs["valid"] <= e["start"] + pd.Timedelta(hours=1))
        o = obs.loc[m]
        bad = o.loc[~o[col].astype("boolean").fillna(True).astype(bool), "valid"]
        out.append(bool((bad <= e[t_col]).any()) if len(bad) else False)
    return np.array(out)


def status_features_for_models(sd):
    """Program-status data at confirmation in the layout used by relapse_predictions."""
    d = sd.rename(columns={"hour_C_local": "hour_local"}).copy()
    for c in ("z", "dz_1h", "z_min_3h", "n_bad_3h", "ts_3h", "hours_since_start"):
        if c not in d:
            d[c] = np.nan
    return d

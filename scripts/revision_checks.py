"""Reproduce the summary figures reported in the manuscript from the files in this repository.

Run from the repository root:  python scripts/revision_checks.py
Inputs: data/gdp_episodes_2023_2025.csv and the CSV files in results/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
rng = np.random.default_rng(2026)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def boot_ratio(num, den, B=2000, seed=11):
    # same resampling as src/paper.py::_ratio_ci (notebook 03)
    i = np.random.default_rng(seed).integers(0, len(num), (B, len(num)))
    r = num[i].sum(1) / den[i].sum(1)
    return [round(100 * float(np.quantile(r, q)), 1) for q in (0.025, 0.975)]


out = {}

# Episode sample
ep = pd.read_csv(ROOT / "data" / "gdp_episodes_2023_2025.csv")
for c in ["start", "actual_end", "R"]:
    ep[c] = pd.to_datetime(ep[c], utc=True)
w = ep[ep["weather"]]
bad = w["bad_at_start"].astype(str).eq("True")
interp = w[bad & w["R"].notna()]
out["sample"] = {"weather_programs": len(w), "adverse_weather_near_start": int(bad.sum()),
                 "sustained_recovery": len(interp),
                 "recorded_end_before_start": int((interp["actual_end"] < interp["start"]).sum())}

# Attributable delay: share from R, share after confirmation (R + 60 min), leave one airport out
p = pd.read_csv(RES / "attributable_delay_relapse_taf" / "placebo_episodes.csv")
p = p[p["interpretable"]].copy()
p["start"] = pd.to_datetime(p["start"], utc=True)
curve = pd.read_csv(RES / "ground_stops_tradeoff" / "tradeoff_curve.csv")
tot, post = p["gd_attr_min"].sum() / 60, p["post_attr_min"].sum() / 60
first_hour = float(curve.loc[curve["wait_min"] == 60, "attr_delay_h"].iloc[0])
bad_ids = interp.loc[interp["actual_end"] < interp["start"], ["ctl", "start"]]
keep = ~p.set_index(["ctl", "start"]).index.isin(list(map(tuple, bad_ids.to_numpy())))
out["delay"] = {
    "adjusted_total_h": round(tot), "adjusted_from_R_h": round(post),
    "share_from_R_pct": round(100 * post / tot, 1),
    "share_from_R_ci": boot_ratio(p["post_attr_min"].to_numpy(), p["gd_attr_min"].to_numpy()),
    "adjusted_first_hour_after_R_h": round(first_hour),
    "adjusted_after_confirmation_h": round(post - first_hour),
    "share_after_confirmation_pct": round(100 * (post - first_hour) / tot, 1),
    "leave_one_airport_out_pct": {a: round(100 * p.loc[p["ctl"] != a, "post_attr_min"].sum()
                                         / p.loc[p["ctl"] != a, "gd_attr_min"].sum(), 1) for a in sorted(p["ctl"].unique())},
    "share_from_R_excluding_end_before_start_pct": round(100 * p.loc[keep, "post_attr_min"].sum() / p.loc[keep, "gd_attr_min"].sum(), 1),
}

# Weather after confirmation, by program status at confirmation
active = interp["actual_end"] > interp["R"] + pd.Timedelta(minutes=60)
k1, n1 = int(interp.loc[active, "relapse_R"].sum()), int(active.sum())
k0, n0 = int(interp.loc[~active, "relapse_R"].sum()), int((~active).sum())
out["relapse_at_confirmation"] = {
    "all": {"k": k1 + k0, "n": n1 + n0, "pct": round(100 * (k1 + k0) / (n1 + n0), 1)},
    "still_active": {"k": k1, "n": n1, "pct": round(100 * k1 / n1, 1), "wilson_ci": wilson(k1, n1)},
    "already_ended": {"k": k0, "n": n0, "pct": round(100 * k0 / n0, 1), "wilson_ci": wilson(k0, n0)},
}

# Forecast information: AUC on the archived 2025 test predictions, with paired bootstrap differences
t = pd.read_csv(RES / "attributable_delay_relapse_taf" / "taf_test_predictions.csv")
y = t["y"].to_numpy()
auc = {}
for model in ("logit", "gbm"):
    a0, a1 = roc_auc_score(y, t[f"metar_only_{model}"]), roc_auc_score(y, t[f"metar_taf_{model}"])
    d = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], t[f"metar_taf_{model}"].to_numpy()[i]) - roc_auc_score(y[i], t[f"metar_only_{model}"].to_numpy()[i]))
    auc[model] = {"metar_only": round(a0, 3), "metar_taf": round(a1, 3), "difference": round(a1 - a0, 3),
                  "difference_ci": [round(float(np.quantile(d, q)), 3) for q in (0.025, 0.975)]}
out["auc_test_2025"] = {"n": len(y), **auc}

# Delay that elapsed after recovery onset and after confirmation (notebook 06)
sys.path.insert(0, str(ROOT / "src"))
import paper  # noqa: E402
wt = pd.read_csv(RES / "delay_elapsed_after_confirmation" / "waiting_after_confirmation_episodes.csv")
ws = paper.waiting_summary(wt)
out["delay_elapsed"] = {k: ws[k] for k in ("after_R", "after_C", "programs_active_at_C",
                                             "by_airport_attr_share_after_C", "by_type_attr_share_after_C")}

print(json.dumps(out, indent=1, default=float))

# Extended analyses (notebook 07): delay shares with a single truncation rule, robustness and new analyses
ext = json.loads((RES / "extended_analyses" / "extended_analyses.json").read_text())
ds = ext["delay_shares"]
pick = lambda b: {k: {"observed_pct": round(b[k]["share_observed"]["pct"], 1),
                      "positive_excess_pct": round(b[k]["share_positive_excess"]["pct"], 1),
                      "positive_excess_ci": [round(x, 1) for x in b[k]["share_positive_excess"]["ci"]]}
                  for k in ("departing_from_R", "elapsed_after_R", "elapsed_after_C")}
out["extended"] = {
    "flight_assignment": ds["counts"],
    "main_selection": {"episodes": ds["flight_sets"]["main"]["episodes"], "flights": ds["flight_sets"]["main"]["flights"],
                       **pick(ds["flight_sets"]["main"])},
    "original_selection": pick(ds["flight_sets"]["original_selection"]),
    "runway_proxy_after_C_pct": round(ds["runway_proxy"]["elapsed_after_C"]["share_positive_excess"]["pct"], 1),
    "gbm_baseline_after_C_pct": round(ext["baseline_gbm"]["shares"]["elapsed_after_C"]["share_positive_excess"]["pct"], 1),
    "concentration_after_C": {k: ext["concentration"]["after_C"][k] for k in ("episodes_for_50pct", "share_top_10pct_episodes", "drop_top")},
    "status_odds_ratio_adjusted": {k: ext["status_at_confirmation"]["models"]["plus_weather_taf"][k] for k in ("odds_ratio", "or_ci", "p_cluster")},
    "restriction_6h_given_adverse_vs_not": [ext["cancellation_contingency"]["6h"]["restriction_given_adverse"],
                                           ext["cancellation_contingency"]["6h"]["restriction_given_no_adverse"]],
    "taf_auc": {k: {m: v[f"auc_{m}"] for m in ("logit", "gbm")} for k, v in ext["taf_validation"].items()},
}
print(json.dumps(out["extended"], indent=1, default=float))

# Delay elapsed since recovery onset, by elapsed time (notebook 08)
cur = pd.read_csv(RES / "extended_analyses" / "elapsed_delay_curve.csv").set_index("t_min")
out["elapsed_curve"] = {"positive_excess_h_at": {f"{t // 60} h": round(float(cur.loc[t, "positive_excess_h"])) for t in (60, 180, 240)},
                        "positive_excess_h_final": round(float(cur["positive_excess_h"].iloc[-1])),
                        "programs_active_at": {f"{t // 60} h": int(cur.loc[t, "programs_active"]) for t in (60, 180)}}
print(json.dumps(out["elapsed_curve"], indent=1))

# Further sensitivity and timing checks (notebook 09)
fc = json.loads((RES / "further_checks" / "further_checks.json").read_text())
fi = fc["from_issue"]
db = fc["day_bootstrap"]
out["further_checks"] = {
    "from_issue": {"flights_scheduled_before_issue": fi["flights_scheduled_before_issue"],
                   "delay_before_issue_h": round(fi["delay_before_issue_h"]),
                   "after_C_positive_excess_pct": round(fi["from_issue"]["elapsed_after_C"]["share_positive_excess"]["pct"], 1),
                   "after_C_positive_excess_ci": [round(x, 1) for x in fi["from_issue"]["elapsed_after_C"]["share_positive_excess"]["ci"]]},
    "eligibility_timing": fc["eligibility_timing"],
    "day_bootstrap_ci": {k: [round(x, 3) for x in v["ci"]] for k, v in db.items()},
    "contingency_6h_by_class": fc["cancellation_contingency"]["6h"]["by_weather_class"],
}
print(json.dumps(out["further_checks"], indent=1, default=float))

import numpy as np
import pandas as pd
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import paper as P

TZ = {"EWR": "America/New_York"}
UTC = lambda s: pd.Timestamp(s, tz="UTC")


def _world():
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-06-01", "2024-06-30", tz="UTC")
    rows = []
    for d in days:
        for h in range(12, 24):
            for _ in range(4):
                arr = d + pd.Timedelta(hours=h, minutes=int(rng.integers(0, 60)))
                rows.append({"dest": "EWR", "origin": "ORD", "sched_arr": arr, "dep_delay": 10.0, "nas_delay": 0.0,
                             "cancelled": 0, "act_dep": arr - pd.Timedelta(hours=2) + pd.Timedelta(minutes=10)})
    fl = pd.DataFrame(rows)
    start, end, R = UTC("2024-06-10 16:00"), UTC("2024-06-10 22:00"), UTC("2024-06-10 19:00")
    m = (fl["sched_arr"] >= start) & (fl["sched_arr"] <= end)
    fl.loc[m, "dep_delay"] = 40.0
    fl.loc[m, "act_dep"] = fl.loc[m, "sched_arr"] - pd.Timedelta(hours=2) + pd.Timedelta(minutes=40)
    ep = pd.DataFrame([{"ctl": "EWR", "start": start, "actual_end": end, "planned_end_at_end": end, "weather": True,
                        "wx_type": "ceiling_vis", "R": R, "bad_at_start": True, "state": "good"}])
    t = pd.date_range("2024-05-31", "2024-07-01", freq="1h", tz="UTC")
    good = ~((t >= start - pd.Timedelta(hours=1)) & (t < R))
    metar = {"EWR": pd.DataFrame({"valid": t, "good": good})}
    return fl, ep, metar


def test_placebo_removes_baseline():
    fl, ep, metar = _world()
    pool = P.baseline_pool(fl, ep, metar, TZ)
    assert len(pool) and (pool["dep_delay"] == 10).all()
    fine, coarse = P.baseline_table(pool, TZ)
    att = P.attributable_stakes(ep, fl, fine, coarse, TZ)
    r = att.iloc[0]
    assert np.isclose(r["gd_attr_min"], 30 * r["n_flights"])
    assert r["n_post"] > 0 and np.isclose(r["post_attr_min"], 30 * r["n_post"])
    s = P.placebo_summary(att)
    assert 0 < s["dep"]["share_attr"] < 1 and np.isclose(s["dep"]["baseline_absorbs_post_R"], 0.25)


def test_km_and_logrank():
    t = np.array([1, 2, 3, 4, 5, 6.])
    d = np.array([1, 1, 0, 1, 0, 1])
    km = P.kaplan_meier(t, d)
    # S(1)=5/6, S(2)=4/6, S(4)=4/6*2/3, S(6)=0
    assert np.isclose(km.set_index("t").loc[4, "S"], 4 / 6 * 2 / 3) and km["S"].iloc[-1] == 0
    rng = np.random.default_rng(1)
    a, b = rng.exponential(60, 300), rng.exponential(200, 300)
    lr = P.logrank(np.r_[a, b], np.ones(600, int), np.r_[np.zeros(300), np.ones(300)])
    assert lr["p"] < 1e-6
    lr0 = P.logrank(np.r_[a, rng.exponential(60, 300)], np.ones(600, int), np.r_[np.zeros(300), np.ones(300)])
    assert lr0["p"] > 0.001


def test_relapse_durations():
    fl, ep, metar = _world()
    d = P.relapse_durations(ep, metar)
    assert len(d) == 1 and d["event"].iloc[0] == 0 and d["t_min"].iloc[0] == 360
    metar["EWR"].loc[metar["EWR"]["valid"] == UTC("2024-06-10 21:00"), "good"] = False
    d = P.relapse_durations(ep, metar)
    assert d["event"].iloc[0] == 1 and d["t_min"].iloc[0] == 60


def test_reliability_calibrated():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    tab, bs, ece = P.reliability(y, p)
    assert ece < 0.02 and abs(bs - np.mean(p * (1 - p))) < 0.01


def test_parse_gs_and_title():
    txt = ("ATCSCC ADVZY 045 EWR/ZNY 07/14/2023 CDM GROUND STOP\nCTL ELEMENT: EWR\nGROUND STOP PERIOD: 14/2015Z - 14/2100Z\n"
           "IMPACTING CONDITION: WEATHER / THUNDERSTORMS\nSIGNATURE: 23/07/14 20:16")
    r = P.parse_gs(txt, "CDM GROUND STOP", "EWR/ZNY")
    assert r["ctl"] == "EWR" and not r["gs_cnx"] and r["sig_utc"] == UTC("2023-07-14 20:16")
    assert P.parse_gs(txt, "CDM GS CNX", "EWR/ZNY")["gs_cnx"]
    assert P.is_gs_title("CDM GROUND STOP") and not P.is_gs_title("PROPOSED GROUND STOP") and not P.is_gs_title("GROUND DELAY PROGRAM")


def test_reintervention_and_tradeoff():
    fl, ep, metar = _world()
    ep = ep.assign(outcome="cnx", early=True)
    gs = pd.DataFrame([{"ctl": "EWR", "sig_utc": UTC("2024-06-11 01:00"), "gs_cnx": False},
                       {"ctl": "EWR", "sig_utc": UTC("2024-06-10 22:30"), "gs_cnx": True}])
    d = P.reintervention(ep, gs, metar)
    assert d["gs_next_h"].iloc[0] == 3 and d["gs_6h"].iloc[0] and not d["gs_2h"].iloc[0] and d["any_6h"].iloc[0]
    assert d["metar_relapse"].iloc[0] == False  # noqa: E712
    bg = P.gs_background(gs, ep, TZ, n_per_airport=50)
    s = P.reintervention_summary(d, bg)
    assert s["6h"]["any"] == 1.0 and "EWR" in bg
    pool = P.baseline_pool(fl, ep, metar, TZ)
    fine, coarse = P.baseline_table(pool, TZ)
    curve, lag = P.tradeoff_curve(ep, fl, fine, coarse, TZ, metar)
    assert curve["attr_delay_h"].is_monotonic_increasing and curve["attr_delay_h"].iloc[0] >= 0
    assert np.isclose(lag["median_lag_min"], 180) and (curve["relapse_2h"].dropna() == 0).all()


def test_waiting_after_confirmation():
    fl, ep, metar = _world()
    fl["sched_dep"] = fl["sched_arr"] - pd.Timedelta(hours=2)
    pool = P.baseline_pool(fl, ep, metar, TZ)
    fine, coarse = P.baseline_table(pool, TZ)
    wt = P.waiting_after_confirmation(ep, fl, fine, coarse, TZ)
    r = wt.iloc[0]
    # every elapsed amount is bounded by the flight delay and shrinks as the cut-off moves later
    assert 0 < r["elapsed_after_C_min"] <= r["elapsed_after_R_min"] <= r["gd_min"]
    assert r["elapsed_after_C_attr_min"] <= r["elapsed_after_C_min"]
    # a flight scheduled at 18:00 departing at 18:40 has 40 min of delay; with C = 20:00 none of it is after C
    s = P.waiting_summary(wt, B=50)
    assert s["after_C"]["share_of_total_delay"]["pct"] <= s["after_R"]["share_of_total_delay"]["pct"]

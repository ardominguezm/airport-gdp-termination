"""Tests on fixtures that reproduce the layout of real ATCSCC advisory pages.

Message bodies are copied from public advisories (DTW 2024-07-19 CNX, EWR 2022-06-02 GDP);
the page wrapper mimics the table layout with <br>-separated lines.
"""
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gdp  # noqa: E402


def page(title_line, body, eff, sig):
    lines = "<br>".join(body.strip().splitlines())
    return f"""<html><body><div>Air Traffic Control System Command Center ATCSCC Home | Products</div>
    <table><tr><th colspan=2>{title_line}</th></tr>
    <tr><td>MESSAGE:</td><td>{lines}</td></tr>
    <tr><td>EFFECTIVE TIME:</td><td>{eff}</td></tr>
    <tr><td>SIGNATURE:</td><td>{sig}</td></tr></table></body></html>"""


DTW_CNX = page("ATCSCC ADVZY 101 DTW/ZOB 07/19/2024 CDM GROUND DELAY PROGRAM CNX", """
CTL ELEMENT: DTW
ELEMENT TYPE: APT
ADL TIME: 1558Z
GDP CNX PERIOD: 19/1558Z - 19/2223Z
DISREGARD EDCTS FOR DEST DTW
COMMENTS: OBJECTIVES MET
""", "191559-192323", "24/07/19 16:00")

EWR_GDP = page("ATCSCC ADVZY 099 EWR/ZNY 06/02/2022 CDM GROUND DELAY PROGRAM", """
CTL ELEMENT: EWR
ELEMENT TYPE: APT
ADL TIME: 1734Z
DELAY ASSIGNMENT MODE: UDP
ARRIVALS ESTIMATED FOR: 02/1734Z - 03/0259Z
CUMULATIVE PROGRAM PERIOD: 02/1734Z - 03/0259Z
PROGRAM RATE: 44/38/24/24/24/24/28/32/32/32
FLT INCL: ALL CONTIGUOUS US DEP
MAXIMUM DELAY: 410
AVERAGE DELAY: 110
IMPACTING CONDITION: WEATHER / THUNDERSTORMS
COMMENTS: ARR 22L DEP 22R, FROM STATUS, GROUND STOP CANCELED FLIGHTS
""", "021737 - 030359", "22/06/02 17:41")


def test_parse_cnx():
    r = gdp.parse_advisory(DTW_CNX)
    assert r["kind"] == "cnx" and r["ctl"] == "DTW"
    assert r["sig_utc"] == datetime(2024, 7, 19, 16, 0, tzinfo=timezone.utc)
    assert r["cnx_start"] == datetime(2024, 7, 19, 15, 58, tzinfo=timezone.utc)
    assert r["cnx_end"] == datetime(2024, 7, 19, 22, 23, tzinfo=timezone.utc)
    assert r["comments"] == "OBJECTIVES MET"


def test_parse_gdp_crosses_midnight():
    r = gdp.parse_advisory(EWR_GDP)
    assert r["kind"] == "gdp" and r["ctl"] == "EWR"
    assert r["period_start"] == datetime(2022, 6, 2, 17, 34, tzinfo=timezone.utc)
    assert r["period_end"] == datetime(2022, 6, 3, 2, 59, tzinfo=timezone.utc)
    assert r["program_rate"].startswith("44/38") and r["avg_delay"] == 110 and r["max_delay"] == 410
    assert "THUNDERSTORMS" in r["condition"]


def test_resolve_month_boundary():
    ref = datetime(2024, 7, 31, 23, 0, tzinfo=timezone.utc)
    assert gdp.resolve_day_time("01", "0300", ref) == datetime(2024, 8, 1, 3, 0, tzinfo=timezone.utc)
    ref = datetime(2024, 8, 1, 1, 0, tzinfo=timezone.utc)
    assert gdp.resolve_day_time("31", "2200", ref) == datetime(2024, 7, 31, 22, 0, tzinfo=timezone.utc)


def test_parse_list_both_layouts():
    html = """<table>
    <tr><td><a href="adv_otherdis?advn=101&amp;adv_date=07192024&amp;facId=DTW%2FZOB&amp;title=CDM+GROUND+DELAY+PROGRAM+CNX&amp;titleDate=07%2F19%2F24">101</a></td>
        <td>DTW/ZOB</td><td>07/19/24</td><td>CDM GROUND DELAY PROGRAM CNX</td><td>07/19/24 16:00</td></tr>
    <tr><td><a href="/adv/adv_otherdis.jsp?adv_date=07192024&amp;advn=119">119</a> MSP/ZMP 07/19/24 CDM GROUND DELAY PROGRAM 07/19/24 18:28</td></tr>
    <tr><td><a href="adv_otherdis?advn=5&amp;adv_date=07192024&amp;facId=DCC&amp;title=OPERATIONS+PLAN">5</a></td></tr>
    </table>"""
    rows = pd.DataFrame(gdp.parse_list(html, date(2024, 7, 19)))
    assert set(rows["advn"]) == {101, 119, 5}
    r119 = rows.set_index("advn").loc[119]
    assert r119["fac"] == "MSP/ZMP" and "GROUND DELAY PROGRAM" in r119["title"]
    assert r119["url"].startswith("https://www.fly.faa.gov/adv/adv_otherdis.jsp?")
    gd = rows[rows["title"].map(gdp.is_gdp_title)]
    assert set(gd["advn"]) == {101, 119}


def _utc(x):
    ts = pd.Timestamp(x)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _adv(ctl, kind, sig, ps=None, pe=None, cs=None, ce=None, cond="WEATHER / LOW CEILINGS", advn=1):
    u = lambda x: None if x is None else _utc(x).floor("s").to_pydatetime()
    return {"ctl": ctl, "kind": kind, "sig_utc": u(sig), "period_start": u(ps), "period_end": u(pe),
            "cnx_start": u(cs), "cnx_end": u(ce), "condition": cond, "program_rate": "30",
            "avg_delay": 40.0, "comments": "", "advn": advn}


def test_episodes():
    adv = pd.DataFrame([
        _adv("SFO", "proposed", "2024-07-01 13:00", "2024-07-01 14:00", "2024-07-01 22:00"),
        _adv("SFO", "gdp", "2024-07-01 13:30", "2024-07-01 14:00", "2024-07-01 22:00"),
        _adv("SFO", "revision", "2024-07-01 16:00", "2024-07-01 14:00", "2024-07-01 23:00"),
        _adv("SFO", "cnx", "2024-07-01 18:01", cs="2024-07-01 18:00", ce="2024-07-02 06:30"),
        _adv("SFO", "gdp", "2024-07-02 13:30", "2024-07-02 14:00", "2024-07-02 20:00"),
        _adv("SFO", "gdp", "2024-07-03 13:30", "2024-07-03 14:00", "2024-07-03 20:00", cond="VOLUME / VOLUME"),
        _adv("EWR", "cnx", "2024-07-05 18:00", cs="2024-07-05 18:00", ce="2024-07-05 20:00"),
    ])
    ep = gdp.build_episodes(adv)
    sfo = ep[ep.ctl == "SFO"].reset_index(drop=True)
    assert list(sfo.outcome) == ["cnx", "expired", "open_at_end"]
    # slack uses the last program advisory (23:00), not the end of GDP CNX PERIOD (06:30 next day)
    assert sfo.loc[0, "n_ext"] == 1 and abs(sfo.loc[0, "slack_h"] - 5.0) < 1e-9 and sfo.loc[0, "early"]
    assert sfo.loc[0, "cnx_period_end"] == pd.Timestamp("2024-07-02 06:30", tz="UTC")
    assert sfo.loc[1, "slack_h"] == 0 and not sfo.loc[1, "early"]
    assert sfo.loc[0, "weather"] and not sfo.loc[2, "weather"] and sfo.loc[0, "wx_type"] == "ceiling_vis"
    assert ep[ep.ctl == "EWR"].outcome.iloc[0] == "cnx_orphan"


def synth_metar(start, hours, recover_at_h, relapse=False, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range(_utc(start).floor("30min") - pd.Timedelta(hours=2), periods=int((hours + 8) * 2), freq="30min")
    h = (t - _utc(start)).total_seconds() / 3600
    good = h >= recover_at_h
    if relapse:
        good = good & ~((h >= recover_at_h + 1.5) & (h < recover_at_h + 2.5))
    ceil = np.where(good, 5000, 600) + rng.normal(0, 50, len(t))
    df = pd.DataFrame({"valid": t.tz_convert(None).astype(str), "vsby": np.where(good, 10, 2.0),
                       "skyc1": "OVC", "skyl1": ceil, "wxcodes": "", "sknt": 8, "gust": np.nan})
    return gdp.metar_features(df)


def test_recovery_and_rules():
    obs = synth_metar("2024-07-01 14:00", 10, 4.0)
    R, bad0 = gdp.recovery_times(obs, pd.Timestamp("2024-07-01 14:00", tz="UTC"), pd.Timestamp("2024-07-02 06:00", tz="UTC"))
    assert bad0 and R == pd.Timestamp("2024-07-01 18:00", tz="UTC")
    t2 = gdp.first_k_good(obs, pd.Timestamp("2024-07-01 14:00", tz="UTC"), pd.Timestamp("2024-07-02", tz="UTC"), 2)
    assert t2 == pd.Timestamp("2024-07-01 18:30", tz="UTC")
    assert gdp.relapse_after(obs, R) == 0.0
    obs2 = synth_metar("2024-07-01 14:00", 10, 4.0, relapse=True)
    assert gdp.relapse_after(obs2, R) == 1.0


def test_flights_utc():
    df = pd.DataFrame({"FlightDate": ["2024-07-01", "2024-07-01"], "Origin": ["LAX", "ORD"], "Dest": ["SFO", "EWR"],
                       "CRSDepTime": ["2330", "1000"], "CRSArrTime": ["0100", "1315"], "DepDelay": ["30", "60"],
                       "ArrDelay": ["25", "50"], "Cancelled": ["0", "0"], "Diverted": ["0", "0"],
                       "CRSElapsedTime": ["90", "135"], "ActualElapsedTime": ["85", "125"], "AirTime": ["60", "110"],
                       "NASDelay": ["0", "50"]})
    f = gdp.flights_utc(df).set_index("dest")
    assert f.loc["SFO", "sched_arr"] == pd.Timestamp("2024-07-02 08:00", tz="UTC")  # 01:00 PDT next day
    assert f.loc["EWR", "sched_arr"] == pd.Timestamp("2024-07-01 17:15", tz="UTC")  # 13:15 EDT
    assert f.loc["EWR", "act_dep"] == pd.Timestamp("2024-07-01 16:00", tz="UTC")    # sched dep 15:00Z + 60


def test_end_to_end_synthetic():
    rng = np.random.default_rng(1)
    advs, metar_frames, flights = [], [], []
    for d in pd.date_range("2023-01-02", "2025-12-20", freq="4D", tz="UTC"):
        start = d + pd.Timedelta(hours=14)
        rec_h = rng.uniform(1, 6)
        relapse = rng.random() < 0.3
        lag = rng.uniform(0.5, 3)
        cancel = start + pd.Timedelta(hours=rec_h + lag)
        planned = start + pd.Timedelta(hours=rec_h + lag + rng.uniform(1, 4))
        advs += [_adv("SFO", "gdp", start - pd.Timedelta(minutes=30), start, planned),
                 _adv("SFO", "cnx", cancel, cs=cancel, ce=planned)]
        metar_frames.append(synth_metar(start, 12, rec_h, relapse, seed=int(rng.integers(1e9))))
        for k in range(30):
            sa = start + pd.Timedelta(minutes=20 * k)
            dep = sa - pd.Timedelta(minutes=90) + pd.Timedelta(minutes=45)
            flights.append({"dest": "SFO", "origin": "LAX", "sched_arr": sa, "dep_delay": 45.0, "arr_delay": 45.0,
                            "nas_delay": 45.0, "air_time": 60 + rng.normal(0, 3), "cancelled": 0, "diverted": 0,
                            "act_arr": sa + pd.Timedelta(minutes=45), "sched_dep": sa - pd.Timedelta(minutes=90), "act_dep": dep})
    ep = gdp.build_episodes(pd.DataFrame(advs))
    obs = pd.concat(metar_frames).sort_values("valid").drop_duplicates("valid").reset_index(drop=True)
    epw, events = gdp.episode_weather(ep, {"SFO": obs})
    fl = gdp.add_air_excess(pd.DataFrame(flights))
    stakes = gdp.delay_stakes(epw, fl)
    pairs, km = gdp.km_coefficients({"SFO": obs}, epw)
    rel = gdp.relapse_model(events)
    s = gdp.evaluate(ep, epw, stakes, km, rel)
    assert s["episodes_total"] == len(ep) and s["weather_episodes_by_airport"]["SFO"] == len(ep)
    assert abs(s["share_early"] - 1.0) < 1e-9          # every synthetic GDP cancelled >= 1 h early
    assert 0 < s["unnecessary_share"] < 1
    assert s["median_lag_h"] > 0.5
    assert s["verdict"] in {"NO_GO_DATA", "NO_GO_STAKES", "NO_GO_DETERMINISTIC", "REFORMULATE_FIXED_RULE_SUFFICES", "GO"}
    import json
    json.dumps(s)


def test_empty_comment_does_not_swallow_next_line():
    html = DTW_CNX.replace("COMMENTS: OBJECTIVES MET", "COMMENTS:")
    assert gdp.parse_advisory(html)["comments"] == ""


def test_convection_ring():
    t = pd.date_range("2024-07-01 18:00", periods=8, freq="30min", tz="UTC")
    apt = gdp.metar_features(pd.DataFrame({"valid": t.tz_convert(None).astype(str), "vsby": 10, "skyc1": "SCT", "skyl1": 5000,
                                           "wxcodes": "", "sknt": 5, "gust": np.nan,
                                           "metar": ["KEWR 011800Z 25005KT 10SM SCT050CB 30/20 A2990 RMK CB DSNT W"] + ["KEWR 25005KT 10SM SCT050"] * 7}))
    assert apt["conv"].tolist()[:2] == [True, False]
    ring = pd.Series([1.0, 1.0, 0, 0, 0, 0, 0, 0], index=t).resample("15min").max().fillna(0).rolling("60min").max()
    o = gdp.add_ring(apt, ring)
    assert not o["good_conv"].iloc[0] and not o["good_conv"].iloc[2] and o["good_conv"].iloc[-1]
    assert o["good"].iloc[2]   # airport alone looks good while the ring still has convection


TAF_ROWS = [  # shaped like the IEM taf.py CSV: one row per forecast group, raw text of the group
    ("KSFO", "2024-07-10T11:20Z", "2024-07-10T12:00Z", "KSFO 101120Z 1012/1118 27008KT P6SM OVC008"),
    ("KSFO", "2024-07-10T11:20Z", "2024-07-10T17:00Z", "FM101700 28012KT P6SM BKN015"),
    ("KSFO", "2024-07-10T11:20Z", "2024-07-10T19:00Z", "FM101900 29015G22KT P6SM FEW020"),
    ("KSFO", "2024-07-10T11:20Z", "2024-07-10T19:00Z", "TEMPO 1019/1021 BKN012"),
    ("KSFO", "2024-07-10T17:30Z", "2024-07-10T18:00Z", "KSFO 101730Z AMD 1018/1118 28010KT 1 1/2SM BR OVC006"),
    ("KSFO", "2024-07-10T17:30Z", "2024-07-10T21:00Z", "FM102100 29014KT P6SM SKC"),
]


def taf_df():
    return pd.DataFrame(TAF_ROWS, columns=["station", "valid", "fx_valid", "raw"])


def test_parse_taf_group():
    g = gdp.parse_taf_group("TEMPO 1320/1323 3SM TSRA BKN030CB")
    assert g["kind"] == "tempo" and g["vis"] == 3 and g["ceil"] == 3000 and g["ts"]
    g = gdp.parse_taf_group("KSFO 101730Z AMD 1018/1118 28010KT 1 1/2SM BR OVC006")
    assert g["kind"] == "base" and abs(g["vis"] - 1.5) < 1e-9 and g["ceil"] == 600 and g["amd"] and not g["ts"]
    g = gdp.parse_taf_group("FM101900 29015G32KT P6SM FEW020")
    assert g["gust"] == 32 and g["ceil"] == 12000 and g["vis"] >= 6


def test_taf_groups_and_features():
    g = gdp.taf_groups(taf_df())
    first = g[g["valid"] == pd.Timestamp("2024-07-10 11:20", tz="UTC")].set_index("fx_valid")
    assert first.loc[pd.Timestamp("2024-07-10 12:00", tz="UTC"), "end"] == pd.Timestamp("2024-07-10 17:00", tz="UTC")
    tempo = first[first["kind"] == "tempo"].iloc[0]
    assert tempo["end"] == pd.Timestamp("2024-07-10 21:00", tz="UTC") and bool(tempo["bad"])
    # at 16:00 only the 11:20 TAF exists: bad now (OVC008), good from 17:00 (BKN015 is still < 3000 ft -> bad), FEW020 at 19:00
    f = gdp.taf_features(g, pd.Timestamp("2024-07-10 16:00", tz="UTC"))
    assert f["taf_bad_now"] == 1 and f["taf_hours_to_good"] == 3.0 and f["taf_amd"] == 0 and f["taf_age_h"] > 4.6
    # at 17:45 the amended TAF is the latest: still bad, good from 21:00
    f = gdp.taf_features(g, pd.Timestamp("2024-07-10 17:45", tz="UTC"))
    assert f["taf_amd"] == 1 and f["taf_bad_2h"] == 1 and abs(f["taf_hours_to_good"] - 3.25) < 1e-9
    # at 19:30 (11:20 TAF would say good + TEMPO bad) but the 17:30 AMD governs
    f = gdp.taf_features(g, pd.Timestamp("2024-07-10 19:30", tz="UTC"))
    assert f["taf_bad_now"] == 1 and f["taf_tempo_bad_2h"] == 0


def test_net_saving_by_hand():
    # FAA cancels at 600; planned end 900. Three program flights.
    a = {"C": 600.0, "end": 900.0, "dep": np.array([550.0, 650.0, 700.0]), "sdep": np.array([500.0, 560.0, 640.0]),
         "sarr": np.array([620.0, 720.0, 760.0]), "g": np.array([50.0, 90.0, 60.0]),
         "bad": np.array([False, False, True]), "gbar": 40.0}
    # cancel at 580: flights 2 and 3 still on ground -> save min(90, 650-580)=70 and min(60, 700-640)=60;
    # exposure: bad arrivals after 580 = 1 (flight 3) vs after 600 = 1 -> no change
    net, save, extra, dexp = gdp.net_saving(a, 580.0, H=15, w=2)
    assert save == 130 and extra == 0 and dexp == 0 and net == 130
    # cancel at 750 (later than FAA): flights departing in (600, 750] = 2 get gbar=40 each; exposure after 750 = 1 (sarr 760) -> 0 change
    net, save, extra, dexp = gdp.net_saving(a, 750.0, H=15, w=2)
    assert extra == 80 and dexp == 0 and net == -80
    # cancel at 770: exposure drops by 1 -> credit 2*15
    net, *_ = gdp.net_saving(a, 770.0, H=15, w=2)
    assert net == -80 + 30
    assert gdp.net_saving(a, 600.0, 15, 2)[0] == 0


def test_replay_end_to_end_synthetic():
    rng = np.random.default_rng(4)
    epw_rows, obs_frames, flights, taf_rows = [], [], [], []
    for d in pd.date_range("2023-01-03", "2025-12-20", freq="3D", tz="UTC"):
        start = d + pd.Timedelta(hours=14)
        rec = start + pd.Timedelta(hours=float(rng.uniform(1, 4)))
        relapse = rng.random() < 0.25
        C = rec + pd.Timedelta(hours=2)                  # FAA always waits 2 h after recovery
        end = C + pd.Timedelta(hours=2)
        epw_rows.append({"ctl": "SFO", "start": start, "actual_end": C, "current_end": end, "outcome": "cnx",
                         "weather": True, "bad_at_start": True, "wx_type": "ceiling_vis"})
        t = pd.date_range(start - pd.Timedelta(hours=3), end + pd.Timedelta(hours=3), freq="30min")
        good = t >= rec
        if relapse:
            good &= ~((t >= rec + pd.Timedelta(hours=1)) & (t < rec + pd.Timedelta(hours=2)))
        obs_frames.append(pd.DataFrame({"valid": t.tz_convert(None).astype(str), "vsby": np.where(good, 10, 2.0),
                                        "skyc1": "OVC", "skyl1": np.where(good, 5000, 500), "wxcodes": "", "sknt": 5, "gust": np.nan}))
        # TAF issued at start: bad until rec (+1 h if relapse), then good -> informative
        iss = start - pd.Timedelta(minutes=40)
        clear = rec + (pd.Timedelta(hours=2) if relapse else pd.Timedelta(0))
        taf_rows += [("KSFO", iss, iss, "27008KT 2SM BR OVC005"), ("KSFO", iss, clear.floor("h"), f"FM{clear.floor('h'):%d%H%M} 28010KT P6SM SCT250")]
        for k in range(24):
            sa = start + pd.Timedelta(minutes=10 * k)
            g = 60.0
            sd = sa - pd.Timedelta(minutes=90)
            flights.append({"dest": "SFO", "origin": "LAX", "sched_arr": sa, "sched_dep": sd, "act_dep": sd + pd.Timedelta(minutes=g),
                            "act_arr": sa + pd.Timedelta(minutes=g), "dep_delay": g, "arr_delay": g, "nas_delay": g,
                            "air_time": 60 + rng.normal(0, 2), "cancelled": 0, "diverted": 0})
    epw = pd.DataFrame(epw_rows)
    obs = gdp.metar_features(pd.concat(obs_frames)).assign(good_conv=lambda d: d["good"])
    metar = {"SFO": obs}
    tg = gdp.taf_groups(pd.DataFrame([(a, b.strftime("%Y-%m-%dT%H:%MZ"), c.strftime("%Y-%m-%dT%H:%MZ"), r) for a, b, c, r in taf_rows],
                                     columns=["station", "valid", "fx_valid", "raw"]))
    eps = gdp.replay_episodes(epw)
    epochs = gdp.build_epochs(eps, metar, {"SFO": gdp.TafIndex(tg)})
    epochs, info = gdp.fit_risk(epochs, 2025)
    fl = gdp.add_air_excess(pd.DataFrame(flights))
    fl.loc[fl.index[::50], ["act_arr", "air_time"]] = [pd.NaT, np.nan]   # diverted flights (no arrival time)
    fl.loc[fl.index[1], "sched_arr"] = pd.NaT                            # DST-ambiguous local time
    pf = gdp.program_flights(eps, fl, metar)
    arrays = gdp.episode_arrays(eps, pf)
    Hc = gdp.calibrate_H(eps, fl, metar)
    res = gdp.replay_verdict(eps, epochs, arrays, Hc["H"])
    assert info["auc_test"] > 0.6
    assert res["test_total_h_learned"] > 0 and res["S1"]       # FAA waits 2 h: state-dependent policy must save
    assert res["verdict"] in {"GO_METHOD", "GO_EMPIRICAL", "NO_GO"}
    import json
    json.dumps(res)
    # stage 2b: queue cost with FAA program rates
    adv = pd.DataFrame({"ctl": "SFO", "kind": "gdp", "sig_utc": eps["start"] - pd.Timedelta(minutes=30),
                        "arr_start": eps["start"], "period_start": eps["start"], "program_rate": "3/3/3/3/3/3/3/3/3/3"})
    adv["issue"] = adv["sig_utc"]
    eps2 = eps.assign(issue_utc=eps["start"] - pd.Timedelta(minutes=30))
    cap = gdp.airport_capacity(fl, metar, eps2, adv)
    maps = gdp.program_rate_maps(adv, eps2)
    qa = gdp.queue_arrays(eps2, fl, metar, maps, cap)
    assert len(qa) == len(eps2) and cap["SFO"]["nominal_bts_per_h"] > 0
    rq, comp = gdp.replay_verdict_q(eps2, epochs, qa)
    json.dumps(rq)
    assert rq["verdict"] in {"GO_METHOD", "GO_EMPIRICAL", "NO_GO"} and len(rq["robustness"]) == 9
    assert set(comp["policy"]) == {"fixed", "taf", "learned"}
    gdp.queue_validation(qa)


def test_fluid_queue_by_hand():
    edges = np.arange(0, 75, 15, dtype=float)               # 4 bins of 15 min
    eta = np.array([1, 2, 3, 4, 5, 6, 20, 21], float)        # 6 arrivals in bin 0, 2 in bin 1
    K = np.array([2, 2, 2, 2], float)
    # backlog after each bin: 4, 4, 2, 0 -> waiting (4 + 4 + 2) * 15 = 150
    assert gdp.fluid_queue(eta, edges, K) == 150


def _qa(bad):
    # bad=True: capacity is reduced (4/h) until t=690, when the FAA world's first arrivals reach the airport.
    # 8 program flights scheduled to arrive every 15 min from t=600, held by the FAA until 600 (C=600)
    sarr = 600.0 + 15 * np.arange(8)
    sdep = sarr - 90
    dep = np.maximum(sdep + 60, 600.0)
    edges = np.arange(480, 1200 + 15, 15, dtype=float)
    return {"C": 600.0, "end": 720.0, "dep": dep, "sdep": sdep, "block": sarr - sdep, "prog": np.ones(8, bool),
            "g": dep - sdep, "gbar": 30.0, "edges": edges, "bad": (edges[:-1] < 690) & bad, "rate": np.full(len(edges) - 1, 4.0),
            "nominal": 40.0, "share": 1.0, "air_excess": np.zeros(8), "_faa": {}}


def test_queue_cost_penalises_release_into_bad_weather():
    good, bad = _qa(False), _qa(True)
    ng = gdp.net_saving_q(good, 540.0, w=2, kappa=1.0)
    nb = gdp.net_saving_q(bad, 540.0, w=2, kappa=1.0)
    assert ng[1] == nb[1] > 0                       # same ground delay saved
    assert ng[3] == 0 and nb[3] > 0                 # extra airborne waiting only with reduced capacity (4/h)
    assert nb[0] < ng[0]
    assert gdp.net_saving_q(bad, 600.0, 2, 1.0)[0] == 0


def test_program_rate_maps():
    adv = pd.DataFrame({"ctl": ["SFO", "SFO", "SFO"], "kind": ["gdp", "revision", "gdp"],
                        "sig_utc": ["2024-07-01 13:30Z", "2024-07-01 15:00Z", "2024-07-05 13:00Z"],
                        "arr_start": ["2024-07-01 14:00Z", "2024-07-01 16:00Z", "2024-07-05 14:00Z"],
                        "period_start": ["2024-07-01 14:00Z"] * 3, "program_rate": ["30/30/36", "40/45", "20"]})
    eps = pd.DataFrame({"eid": ["e1"], "ctl": ["SFO"], "issue_utc": [pd.Timestamp("2024-07-01 13:30", tz="UTC")],
                        "start": [pd.Timestamp("2024-07-01 14:00", tz="UTC")], "C": [pd.Timestamp("2024-07-01 18:00", tz="UTC")]})
    m = gdp.program_rate_maps(adv, eps)["e1"]
    h = lambda s: gdp.to_min(pd.Timestamp(s, tz="UTC"))
    assert m[h("2024-07-01 14:00")] == 30 and m[h("2024-07-01 16:00")] == 40 and m[h("2024-07-01 17:00")] == 45
    assert len(m) == 4                               # the 5 July advisory belongs to another episode

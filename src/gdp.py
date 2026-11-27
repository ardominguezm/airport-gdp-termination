"""Feasibility of GDP early cancellation as an optimal stopping problem.

Self-contained module (embedded verbatim in notebook 21). Four pre-registered questions:

Q1  Can GDP life cycles (issue, revisions, cancellation) be reconstructed from the public
    ATCSCC advisory database for several airports over 2023-2025?
Q2  How often are weather GDPs cancelled before their planned end, by how much, and how much
    ground delay is taken after the weather had already recovered (stakes)?
Q3  Is the recovery of the weather state stochastic (relapses, non-zero diffusion, jumps), or
    an almost deterministic step that a trivial rule would handle?
Q4  Is the relapse risk after an apparent recovery predictable from the state (out of time),
    i.e. is there room for a state-dependent stopping rule beyond a fixed waiting rule?

Data sources (all public, reachable from Colab):
  ATCSCC advisories  https://www.fly.faa.gov/adv/adv_list , adv_otherdis
  METAR              Iowa Environmental Mesonet ASOS download service
  Flights            BTS Reporting Carrier On-Time Performance (PREZIP monthly files)
"""
from __future__ import annotations

import calendar
import io
import json
import math
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import numpy as np
import pandas as pd

FAA_BASE = "https://www.fly.faa.gov/adv/"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
BTS_BASE = "https://www.transtats.bts.gov/PREZIP/"
USER_AGENT = "academic-research GDP feasibility study (Pontificia Universidad Javeriana)"

TZ = {
    "EWR": "America/New_York", "LGA": "America/New_York", "JFK": "America/New_York",
    "BOS": "America/New_York", "PHL": "America/New_York", "ATL": "America/New_York",
    "DCA": "America/New_York", "IAD": "America/New_York", "CLT": "America/New_York",
    "MIA": "America/New_York", "FLL": "America/New_York", "MCO": "America/New_York",
    "DTW": "America/Detroit", "ORD": "America/Chicago", "MDW": "America/Chicago",
    "DFW": "America/Chicago", "IAH": "America/Chicago", "MSP": "America/Chicago",
    "DEN": "America/Denver", "PHX": "America/Phoenix", "SFO": "America/Los_Angeles",
    "LAX": "America/Los_Angeles", "LAS": "America/Los_Angeles", "SEA": "America/Los_Angeles",
    "SAN": "America/Los_Angeles",
}

# ASOS stations within ~50 nm used to detect convection in the terminal area (TS, VCTS, CB/TCU).
RING = {
    "EWR": ["TEB", "CDW", "MMU", "LGA", "JFK", "TTN", "HPN"],
    "LGA": ["JFK", "EWR", "TEB", "HPN", "ISP", "FRG"],
    "JFK": ["LGA", "EWR", "ISP", "FRG", "TEB", "HPN"],
    "BOS": ["BED", "OWD", "BVY", "PVD", "ORH"],
    "PHL": ["PNE", "ILG", "TTN", "ACY", "RDG"],
    "ATL": ["PDK", "FTY", "MGE", "LZU", "FFC"],
    "ORD": ["MDW", "PWK", "DPA", "ARR", "GYY"],
    "SFO": ["OAK", "SJC", "HWD", "SQL", "PAO"],
    "DTW": ["DET", "PTK", "YIP", "ARB", "TTF"],
}

# Pre-registered thresholds (set before seeing data; do not tune on results).
CRITERIA = {
    "q1_min_airports": 3,                 # airports with enough weather GDP episodes
    "q1_min_weather_episodes": 100,       # per airport, whole period
    "q2_min_share_early": 0.30,           # share of weather episodes cancelled >= 1 h early
    "q2_min_median_slack_h": 1.0,         # median slack among early cancellations
    "q2_min_unnecessary_share": 0.10,     # ground delay after weather recovery / total ground delay
    "q3_min_relapse_share": 0.10,         # relapse within 2 h after first sustained recovery
    "q4_min_auc": 0.65,                   # out-of-time AUC of relapse prediction (test year 2025)
    "q4_min_median_lag_h": 0.75,          # median (cancel - weather recovery) among late cancels
}
EARLY_SLACK_H = 1.0
RECOVERY_WINDOW_MIN = 60
RELAPSE_HORIZON_MIN = 120


# ----------------------------------------------------------------------------- utilities
def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    mode = "wb" if isinstance(data, (bytes, bytearray)) else "w"
    with open(tmp, mode) as f:
        f.write(data)
    tmp.replace(path)


def make_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])))
    return s


def resolve_day_time(dd, hhmm, ref):
    """DD/HHMM (UTC) relative to reference datetime ref (UTC); month chosen closest to ref."""
    dd, hh, mm = int(dd), int(str(hhmm)[:2]), int(str(hhmm)[2:4])
    extra = timedelta(0)
    if hh == 24:
        hh, extra = 0, timedelta(days=1)
    best = None
    for dm in (-1, 0, 1):
        y, m = ref.year, ref.month + dm
        if m == 0:
            y, m = y - 1, 12
        elif m == 13:
            y, m = y + 1, 1
        if dd > calendar.monthrange(y, m)[1]:
            continue
        cand = datetime(y, m, dd, hh, mm, tzinfo=timezone.utc) + extra
        if best is None or abs(cand - ref) < abs(best - ref):
            best = cand
    return best


# ----------------------------------------------------------------------------- advisories
def list_url(day):
    q = [("whichAdvisories", "ATCSCC"), ("advisoryCategory", "All"), ("date", day.isoformat())]
    for k in ["airflow", "ctop", "gStop", "gDelay", "route", "other"]:
        q += [(k, "true"), ("_" + k, "on")]
    return FAA_BASE + "adv_list?" + urlencode(q)


ROW_RE = re.compile(r"\b(\d{1,3})\s+([A-Z0-9]{3,4})(?:/([A-Z0-9]{3}))?\s+(\d{2}/\d{2}/\d{2,4})\s+(.+?)\s+(\d{2}/\d{2}/\d{2,4})\s+(\d{2}:\d{2})")


def parse_list(html, day):
    """Return advisory rows (advn, fac, title, url) from an adv_list page."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    rows, seen = [], set()
    for a in soup.find_all("a", href=True):
        href = a["href"].replace("&amp;", "&")
        if "adv_otherdis" not in href and "adv_oisedit_dis" not in href:
            continue
        q = {k: v[0] for k, v in parse_qs(urlparse(href).query).items()}
        tr = a.find_parent("tr")
        rowtext = tr.get_text(" ", strip=True) if tr is not None else a.get_text(" ", strip=True)
        advn = q.get("advn") or q.get("number")
        title = q.get("title", "")
        fac = q.get("facId", "")
        m = ROW_RE.search(rowtext)
        if m:
            advn = advn or m.group(1)
            fac = fac or (m.group(2) + ("/" + m.group(3) if m.group(3) else ""))
            title = title or m.group(5)
        if not advn:
            continue
        key = int(advn)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"day": day.isoformat(), "advn": key, "fac": fac, "title": title.strip(),
                     "rowtext": rowtext[:300], "url": urljoin(FAA_BASE, href)})
    return rows


def is_gdp_title(title):
    t = title.upper()
    return ("GROUND DELAY PROGRAM" in t or re.search(r"\bGDP\b", t) is not None) and "AIRSPACE FLOW" not in t


def adv_url(day, advn):
    return FAA_BASE + "adv_otherdis?" + urlencode([("adv_date", f"{day:%m%d%Y}"), ("advn", advn)])


def scan_day(root, day, session, max_advn=400, max_miss=12, sleep=0.25):
    """Fallback when the list page has no links: walk advisory numbers until misses."""
    rows, miss = [], 0
    for n in range(1, max_advn + 1):
        path = Path(root) / "raw" / "faa_adv" / "adv" / f"{day:%Y%m%d}_{n:03d}.html"
        if path.exists():
            html = path.read_text(errors="replace")
        else:
            r = session.get(adv_url(day, n), timeout=(20, 60))
            html = r.text if r.ok else ""
            time.sleep(sleep)
        m = re.search(r"ADVZY\s+(\d+)\s+([A-Z0-9/]+)\s+(\d{2}/\d{2}/\d{4})\s+([^\n]+?)(?:\s+MESSAGE:|\n|$)", html_text(html)) if html else None
        if not m:
            miss += 1
            if miss >= max_miss and n > 20:
                break
            continue
        miss = 0
        if not path.exists():
            atomic_write(path, html)
        rows.append({"day": day.isoformat(), "advn": n, "fac": m.group(2), "title": m.group(4).strip(),
                     "rowtext": "", "url": adv_url(day, n), "scanned": True})
    return rows


def fetch_lists(root, days, workers=4, sleep=0.25, log=print, allow_scan=True):
    root = Path(root)
    session = make_session()
    out = []

    def one(day):
        path = root / "raw" / "faa_adv" / "lists" / f"{day.isoformat()}.html"
        if not path.exists():
            r = session.get(list_url(day), timeout=(20, 60))
            r.raise_for_status()
            atomic_write(path, r.text)
            time.sleep(sleep)
        rows = parse_list(path.read_text(errors="replace"), day)
        if not rows and allow_scan:
            rows = scan_day(root, day, session, sleep=sleep)
        return rows

    with ThreadPoolExecutor(workers) as ex:
        for i, rows in enumerate(ex.map(one, days)):
            out.extend(rows)
            if (i + 1) % 100 == 0:
                log(f"  listas: {i + 1}/{len(days)} días")
    df = pd.DataFrame(out)
    if df.empty:
        raise RuntimeError("Ninguna lista de avisos devolvió enlaces. Revise el HTML guardado en raw/faa_adv/lists/.")
    return df


def fetch_advisories(root, rows, workers=4, sleep=0.25, log=print):
    root = Path(root)
    session = make_session()

    def one(rec):
        d = date.fromisoformat(rec["day"])
        path = root / "raw" / "faa_adv" / "adv" / f"{d:%Y%m%d}_{int(rec['advn']):03d}.html"
        if not path.exists():
            r = session.get(rec["url"], timeout=(20, 60))
            r.raise_for_status()
            atomic_write(path, r.text)
            time.sleep(sleep)
        return str(path)

    recs = rows.to_dict("records")
    paths = []
    with ThreadPoolExecutor(workers) as ex:
        for i, p in enumerate(ex.map(one, recs)):
            paths.append(p)
            if (i + 1) % 500 == 0:
                log(f"  avisos: {i + 1}/{len(recs)}")
    rows = rows.copy()
    rows["path"] = paths
    return rows


def html_text(html):
    from bs4 import BeautifulSoup
    text = BeautifulSoup(html, "html.parser").get_text("\n")
    lines = [re.sub(r"[ \t\xa0]+", " ", x).strip() for x in text.splitlines()]
    return "\n".join(x for x in lines if x)


PERIOD = r"(\d{2})/(\d{4})Z\s*-\s*(\d{2})/(\d{4})Z"


def classify(title, text):
    t = title.upper()
    if "CNX" in t or "CANCEL" in t or re.search(r"GDP CNX PERIOD", text):
        return "cnx"
    if "PROPOSED" in t:
        return "proposed"
    if "COMPRESSION" in t:
        return "compression"
    if "EXTENSION" in t or "EXTENDED" in t:
        return "extension"
    if "REVISION" in t or "REVISED" in t:
        return "revision"
    if "PUBLIC" in t or "SUBSTITUTION" in t:
        return "other"
    return "gdp"


def parse_advisory(html, title="", fac="", adv_day=None):
    """Parse one ATCSCC GDP advisory page into a flat record (times in UTC)."""
    text = html_text(html)
    rec = {"title": title, "fac": fac}
    m = re.search(r"ADVZY\s+(\d+)\s+([A-Z0-9/]+)\s+(\d{2}/\d{2}/\d{4})\s+([^\n]+?)(?:\s+MESSAGE:|\n|$)", text)
    if m:
        rec["title"] = rec["title"] or m.group(4).strip()
        rec["fac"] = rec["fac"] or m.group(2)
    m = re.search(r"SIGNATURE:\s*(\d{2})/(\d{2})/(\d{2})\s+(\d{2}):(\d{2})", text)
    if m:
        yy, mo, dd, hh, mi = map(int, m.groups())
        sig = datetime(2000 + yy, mo, dd, hh, mi, tzinfo=timezone.utc)
    elif adv_day is not None:
        sig = datetime(adv_day.year, adv_day.month, adv_day.day, 12, tzinfo=timezone.utc)
    else:
        sig = None
    rec["sig_utc"] = sig
    m = re.search(r"CTL ELEMENT:\s*([A-Z0-9]+)", text)
    rec["ctl"] = m.group(1) if m else (rec["fac"].split("/")[0] if rec["fac"] else None)
    rec["kind"] = classify(rec["title"], text)
    m = re.search(r"ADL TIME:\s*(\d{4})Z", text)
    if m and sig is not None:
        adl = sig.replace(hour=int(m.group(1)[:2]) % 24, minute=int(m.group(1)[2:]))
        if adl - sig > timedelta(hours=12):
            adl -= timedelta(days=1)
        elif sig - adl > timedelta(hours=12):
            adl += timedelta(days=1)
        rec["adl_utc"] = adl
    else:
        rec["adl_utc"] = sig
    ref = rec["adl_utc"] or sig
    for key, pat in [("cum", r"(?:ANTICIPATED\s+)?CUMULATIVE PROGRAM PERIOD:\s*" + PERIOD),
                     ("arr", r"(?:ANTICIPATED\s+)?ARRIVALS ESTIMATED FOR:\s*" + PERIOD),
                     ("cnx", r"GDP CNX PERIOD:\s*" + PERIOD)]:
        m = re.search(pat, text)
        if m and ref is not None:
            rec[key + "_start"] = resolve_day_time(m.group(1), m.group(2), ref)
            rec[key + "_end"] = resolve_day_time(m.group(3), m.group(4), ref)
        else:
            rec[key + "_start"] = rec[key + "_end"] = None
    rec["period_start"] = rec["cum_start"] or rec["arr_start"]
    rec["period_end"] = rec["arr_end"] or rec["cum_end"]
    m = re.search(r"(?:ANTICIPATED\s+)?PROGRAM RATE:\s*([\d/]+)", text)
    rec["program_rate"] = m.group(1) if m else None
    m = re.search(r"(?:ANTICIPATED\s+)?AVERAGE DELAY:\s*(\d+)", text)
    rec["avg_delay"] = float(m.group(1)) if m else np.nan
    m = re.search(r"(?:ANTICIPATED\s+)?MAXIMUM DELAY:\s*(\d+)", text)
    rec["max_delay"] = float(m.group(1)) if m else np.nan
    m = re.search(r"IMPACTING CONDITION:[ \t]*([^\n]*)", text)
    rec["condition"] = (m.group(1).strip() or None) if m else None
    m = re.search(r"COMMENTS:[ \t]*([^\n]*)", text)
    rec["comments"] = m.group(1).strip() if m else ""
    m = re.search(r"DELAY ASSIGNMENT MODE:\s*([A-Z]+)", text)
    rec["mode"] = m.group(1) if m else None
    return rec


def parse_all(rows):
    recs = []
    for r in rows.to_dict("records"):
        html = Path(r["path"]).read_text(errors="replace")
        rec = parse_advisory(html, r.get("title", ""), r.get("fac", ""), date.fromisoformat(r["day"]))
        rec.update({"day": r["day"], "advn": r["advn"]})
        recs.append(rec)
    return pd.DataFrame(recs)


# ----------------------------------------------------------------------------- episodes
def build_episodes(adv, gap_h=1.0):
    """Reconstruct GDP episodes per airport from parsed advisories."""
    adv = adv[adv["kind"] != "proposed"].copy()
    adv = adv[adv["sig_utc"].notna()].sort_values(["ctl", "sig_utc", "advn"])
    eps = []
    for ctl, g in adv.groupby("ctl"):
        cur = None

        def close(ep, outcome, end_time, planned_end, cnx_comment="", cnx_period_end=None):
            ep.update({"outcome": outcome, "actual_end": end_time, "planned_end_at_end": planned_end,
                       "cnx_comment": cnx_comment, "cnx_period_end": cnx_period_end})
            eps.append(ep)

        for r in g.to_dict("records"):
            sig = r["sig_utc"]
            if cur is not None and r["kind"] != "cnx" and cur["current_end"] is not None \
                    and sig > cur["current_end"] + timedelta(hours=gap_h):
                close(cur, "expired", cur["current_end"], cur["current_end"])
                cur = None
            if r["kind"] == "cnx":
                cs, ce = r["cnx_start"] or sig, r["cnx_end"]
                if cur is not None:
                    # The end of "GDP CNX PERIOD" is not the program's planned end (smoke run, Jul 2024:
                    # it differs from the last program advisory in 98 % of cases). Planned end = last
                    # program advisory.
                    close(cur, "cnx", cs, cur["current_end"], r["comments"], ce)
                    cur = None
                else:  # cancellation without a recorded implementation (orphan)
                    eps.append({"ctl": ctl, "issue_utc": None, "start": None, "initial_end": None,
                                "current_end": ce, "n_updates": 0, "n_ext": 0, "n_red": 0,
                                "condition": None, "first_rate": None, "avg_delay": np.nan,
                                "outcome": "cnx_orphan", "actual_end": cs, "planned_end_at_end": None,
                                "cnx_comment": r["comments"], "cnx_period_end": ce})
                continue
            if r["period_end"] is None:
                continue
            if cur is None:
                cur = {"ctl": ctl, "issue_utc": sig, "start": r["period_start"] or sig,
                       "initial_end": r["period_end"], "current_end": r["period_end"],
                       "n_updates": 0, "n_ext": 0, "n_red": 0, "condition": r["condition"],
                       "first_rate": r["program_rate"], "avg_delay": r["avg_delay"]}
            else:
                cur["n_updates"] += 1
                if r["period_end"] > cur["current_end"] + timedelta(minutes=5):
                    cur["n_ext"] += 1
                elif r["period_end"] < cur["current_end"] - timedelta(minutes=5):
                    cur["n_red"] += 1
                cur["current_end"] = r["period_end"]
                if not cur["condition"] and r["condition"]:
                    cur["condition"] = r["condition"]
        if cur is not None:
            close(cur, "open_at_end", cur["current_end"], cur["current_end"])
    ep = pd.DataFrame(eps)
    if ep.empty:
        return ep
    for c in ["issue_utc", "start", "initial_end", "current_end", "actual_end", "planned_end_at_end", "cnx_period_end"]:
        ep[c] = pd.to_datetime(ep[c], utc=True)
    ep["slack_h"] = (ep["planned_end_at_end"] - ep["actual_end"]).dt.total_seconds() / 3600
    ep.loc[ep["outcome"].isin(["expired", "open_at_end"]), "slack_h"] = 0.0
    ep["duration_h"] = (ep["actual_end"] - ep["start"]).dt.total_seconds() / 3600
    ep["weather"] = ep["condition"].fillna("").str.upper().str.contains(r"WEATHER|\bWX\b")
    cond = ep["condition"].fillna("").str.upper()
    ep["wx_type"] = np.select([cond.str.contains("THUNDER|TSTM|TS"), cond.str.contains("WIND"),
                               cond.str.contains("CEIL|VIS|FOG|CIG|LOW")],
                              ["thunderstorm", "wind", "ceiling_vis"], "other")
    ep["early"] = (ep["outcome"] == "cnx") & (ep["slack_h"] >= EARLY_SLACK_H)
    ep["year"] = ep["start"].dt.year
    return ep.sort_values(["ctl", "start"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- METAR
def metar_url(station, year):
    q = [("station", station)] + [("data", d) for d in
         ["vsby", "skyc1", "skyl1", "skyc2", "skyl2", "skyc3", "skyl3", "skyc4", "skyl4",
          "wxcodes", "sknt", "gust", "metar"]]
    q += [("year1", year), ("month1", 1), ("day1", 1), ("year2", year + 1), ("month2", 1),
          ("day2", 1), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"),
          ("elev", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"),
          ("report_type", 3), ("report_type", 4)]
    return IEM_URL + "?" + urlencode(q)


def fetch_ring(root, airport, years, log=print):
    """Rolling 60-min convection flag over the ring of nearby stations (15-min grid)."""
    flags = []
    for st in RING.get(airport, []):
        try:
            o = fetch_metar(root, st, years)
        except Exception as e:  # a missing station must not stop the run
            log(f"  anillo {airport}: sin datos de {st} ({str(e)[:80]})")
            continue
        flags.append(o.set_index("valid")["conv"].astype(float).resample("15min").max())
    if not flags:
        return None
    ring = pd.concat(flags, axis=1).max(axis=1).fillna(0.0)
    return ring.rolling("60min").max().rename("ring_conv")


def add_ring(obs, ring):
    """Attach ring convection and the convective-recovery state to airport observations."""
    obs = obs.copy()
    if ring is None:
        obs["ring_conv"] = np.nan
    else:
        r = ring.reset_index().rename(columns={"index": "valid"})
        r.columns = ["valid", "ring_conv"]
        obs = pd.merge_asof(obs.sort_values("valid"), r.sort_values("valid"), on="valid",
                            direction="backward", tolerance=pd.Timedelta("30min"))
    near = obs["conv"] | (obs["ring_conv"].fillna(0) > 0)
    obs["good_conv"] = obs["good"] & ~near
    return obs


def fetch_metar(root, station, years):
    root = Path(root)
    session = make_session()
    frames = []
    for y in years:
        path = root / "raw" / "metar" / f"{station}_{y}.csv"
        if not path.exists():
            r = session.get(metar_url(station, y), timeout=(20, 300))
            r.raise_for_status()
            if not r.text.startswith("station"):
                raise RuntimeError(f"Respuesta METAR inesperada para {station} {y}: {r.text[:200]}")
            atomic_write(path, r.text)
            time.sleep(1.0)
        frames.append(pd.read_csv(path, na_values=["M"], low_memory=False))
    return metar_features(pd.concat(frames, ignore_index=True))


def metar_features(df):
    df = df.copy()
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    ceil = pd.Series(np.inf, index=df.index)
    for i in range(1, 5):
        c, h = df.get(f"skyc{i}"), df.get(f"skyl{i}")
        if c is None or h is None:
            continue
        cov = c.astype(str).str.strip().isin(["BKN", "OVC", "VV"])
        hv = pd.to_numeric(h, errors="coerce")
        ceil = np.where(cov & hv.notna(), np.minimum(ceil, hv), ceil)
    df["ceil_ft"] = np.minimum(np.asarray(ceil, float), 12000.0)
    df["vis_mi"] = pd.to_numeric(df["vsby"], errors="coerce").clip(upper=10)
    wx = df.get("wxcodes", pd.Series("", index=df.index)).fillna("").astype(str)
    raw = df.get("metar", pd.Series("", index=df.index)).fillna("").astype(str)
    body = raw.str.split(" RMK").str[0]
    df["ts"] = wx.str.contains("TS")
    # convection at or near the station: TS/VCTS in present weather or a CB/TCU cloud layer
    df["conv"] = df["ts"] | body.str.contains(r"\bVCTS\b|\d{3}(?:CB|TCU)\b", regex=True)
    df["gust"] = pd.to_numeric(df.get("gust"), errors="coerce")
    df["sknt"] = pd.to_numeric(df.get("sknt"), errors="coerce")
    df = df[df["vis_mi"].notna()].copy()
    # continuous severity state: 0 at IFR-ish limit (ceil 1000 ft or vis 3 mi), higher is better
    df["z"] = np.minimum(np.log(df["ceil_ft"].clip(lower=50) / 1000.0),
                         np.log(df["vis_mi"].clip(lower=0.1) / 3.0))
    df["wind_bad"] = (df["gust"] >= 30) | (df["sknt"] >= 25)
    df["good"] = (df["ceil_ft"] >= 3000) & (df["vis_mi"] >= 5) & ~df["ts"] & ~df["wind_bad"].astype("boolean").fillna(False).astype(bool)
    df["routine"] = df["valid"].dt.minute.between(45, 59) | (df["valid"].dt.minute == 0)
    return df.sort_values("valid").drop_duplicates("valid").reset_index(drop=True)


def recovery_times(obs, start, horizon_end, window_min=RECOVERY_WINDOW_MIN):
    """First sustained recovery after start: every observation in [t, t + window] is good,
    with at least two observations covering >= window - 10 min. Also reports whether the
    weather was bad around the start (otherwise R is not interpretable)."""
    o = obs[(obs["valid"] >= start - pd.Timedelta(hours=1)) & (obs["valid"] <= horizon_end)]
    if o.empty:
        return None, False
    bad_at_start = bool((~o.loc[o["valid"] <= start + pd.Timedelta(hours=1), "good"]).any())
    o = o[o["valid"] >= start]
    t, g = o["valid"].tolist(), o["good"].to_numpy()
    w = pd.Timedelta(minutes=window_min)
    for i in range(len(t)):
        if not g[i]:
            continue
        j = i
        while j + 1 < len(t) and t[j + 1] <= t[i] + w:
            j += 1
        if j > i and g[i:j + 1].all() and t[j] - t[i] >= w - pd.Timedelta(minutes=10):
            return t[i], bad_at_start
    return None, bad_at_start


def first_k_good(obs, start, end, k):
    """Non-anticipative rule: time of the k-th consecutive good observation after start."""
    o = obs[(obs["valid"] >= start) & (obs["valid"] <= end)]
    run = 0
    for t, g in zip(o["valid"], o["good"]):
        run = run + 1 if g else 0
        if run >= k:
            return t
    return None


def relapse_after(obs, t0, horizon_min=RELAPSE_HORIZON_MIN, skip_min=0):
    o = obs[(obs["valid"] > t0 + pd.Timedelta(minutes=skip_min)) &
            (obs["valid"] <= t0 + pd.Timedelta(minutes=skip_min + horizon_min))]
    if len(o) == 0:
        return np.nan
    return float((~o["good"]).any())


def state_features(obs, t0, start):
    o = obs[(obs["valid"] <= t0) & (obs["valid"] >= t0 - pd.Timedelta(hours=3))]
    if o.empty:
        return {}
    last = o.iloc[-1]
    prev = o[o["valid"] <= t0 - pd.Timedelta(minutes=50)]
    z_prev = prev["z"].iloc[-1] if len(prev) else last["z"]
    return {"z": last["z"], "ceil_ft": last["ceil_ft"], "vis_mi": last["vis_mi"],
            "dz_1h": last["z"] - z_prev, "z_min_3h": o["z"].min(), "n_bad_3h": int((~o["good"]).sum()),
            "ts_3h": float(o["ts"].any()), "hours_since_start": (t0 - start).total_seconds() / 3600}


# ----------------------------------------------------------------------------- BTS
BTS_COLS = ["FlightDate", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "DepDelay", "ArrDelay",
            "Cancelled", "Diverted", "CRSElapsedTime", "ActualElapsedTime", "AirTime", "NASDelay"]


def bts_filename(y, m):
    return f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"


def fetch_bts_month(root, y, m):
    root = Path(root)
    path = root / "raw" / "bts" / bts_filename(y, m)
    if not path.exists():
        session = make_session()
        with session.get(BTS_BASE + path.name, stream=True, timeout=(20, 300)) as r:
            r.raise_for_status()
            tmp = path.with_suffix(".zip.part")
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.replace(path)
    return path


def read_bts(path, dests):
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    with zipfile.ZipFile(path) as z:
        member = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(member) as f:
            header = pd.read_csv(f, nrows=0, encoding="utf-8-sig").columns
        lut = {norm(c): c for c in header}
        use = {lut[norm(c)]: c for c in BTS_COLS if norm(c) in lut}
        missing = [c for c in BTS_COLS if c not in use.values()]
        if missing:
            raise ValueError(f"Columnas BTS ausentes: {missing}")
        with z.open(member) as f:
            df = pd.read_csv(f, usecols=list(use), dtype=str, encoding="utf-8-sig").rename(columns=use)
    return flights_utc(df[df["Dest"].isin(dests)])


def _hhmm_to_td(s):
    v = pd.to_numeric(s, errors="coerce")
    return pd.to_timedelta((v // 100) * 60 + v % 100, unit="m")


def flights_utc(df):
    """Arrival-side UTC times for inbound flights (destination local time zone only)."""
    out = []
    for dest, g in df.groupby("Dest"):
        tz = TZ.get(dest)
        if tz is None:
            continue
        g = g.copy()
        num = lambda c: pd.to_numeric(g[c], errors="coerce")
        day = pd.to_datetime(g["FlightDate"])
        dep_td, arr_td = _hhmm_to_td(g["CRSDepTime"]), _hhmm_to_td(g["CRSArrTime"])
        arr_local = day + arr_td + pd.to_timedelta((arr_td < dep_td).astype(int), unit="D")
        sched_arr = arr_local.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
        res = pd.DataFrame({
            "dest": dest, "origin": g["Origin"].to_numpy(), "sched_arr": sched_arr,
            "dep_delay": num("DepDelay"), "arr_delay": num("ArrDelay"), "nas_delay": num("NASDelay"),
            "air_time": num("AirTime"), "cancelled": num("Cancelled").fillna(0).astype(int),
            "diverted": num("Diverted").fillna(0).astype(int)})
        res["act_arr"] = res["sched_arr"] + pd.to_timedelta(res["arr_delay"], unit="m")
        res["sched_dep"] = res["sched_arr"] - pd.to_timedelta(num("CRSElapsedTime"), unit="m")
        res["act_dep"] = res["sched_dep"] + pd.to_timedelta(res["dep_delay"], unit="m")
        out.append(res)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def add_air_excess(fl):
    fl = fl.copy()
    med = fl.groupby(["origin", "dest"])["air_time"].transform("median")
    fl["air_excess"] = fl["air_time"] - med
    return fl


# ----------------------------------------------------------------------------- analysis
def episode_weather(ep, metar_by_station, ks=(1, 2, 3)):
    """Weather recovery time R, rule firing times, relapse labels and state features."""
    rows, events = [], []
    for e in ep.to_dict("records"):
        obs = metar_by_station.get(e["ctl"])
        if obs is None or pd.isna(e["start"]) or not e["weather"]:
            continue
        state = "good_conv" if (e["wx_type"] == "thunderstorm" and "good_conv" in obs) else "good"
        obs = obs.assign(good=obs[state])
        end = e["actual_end"]
        horizon = max(end, e["planned_end_at_end"] if pd.notna(e["planned_end_at_end"]) else end) + pd.Timedelta(hours=6)
        R, bad0 = recovery_times(obs, e["start"], horizon)
        row = {"ctl": e["ctl"], "start": e["start"], "R": R, "bad_at_start": bad0, "state": state}
        if R is not None:
            row["relapse_R"] = relapse_after(obs, R, skip_min=RECOVERY_WINDOW_MIN)
        for k in ks:
            tk = first_k_good(obs, e["start"], horizon, k)
            row[f"tau{k}"] = tk
            if tk is not None:
                lab = relapse_after(obs, tk)
                row[f"relapse_k{k}"] = lab
                if k == 1 and not np.isnan(lab) and bad0:
                    f = state_features(obs, tk, e["start"])
                    f.update({"ctl": e["ctl"], "year": e["start"].year, "wx_type": e["wx_type"],
                              "hour_local": tk.tz_convert(TZ.get(e["ctl"], "UTC")).hour,
                              "month": tk.month, "relapse": lab, "t0": tk, "start": e["start"]})
                    events.append(f)
        rows.append(row)
    w = pd.DataFrame(rows)
    if w.empty:
        return ep.assign(R=pd.NaT), pd.DataFrame()
    for c in ["R"] + [f"tau{k}" for k in ks]:
        w[c] = pd.to_datetime(w[c], utc=True)
    out = ep.merge(w, on=["ctl", "start"], how="left")
    out["lag_h"] = (out["actual_end"] - out["R"]).dt.total_seconds() / 3600
    for k in ks:
        out[f"saving_k{k}_h"] = (out["actual_end"] - out[f"tau{k}"]).dt.total_seconds() / 3600
    return out, pd.DataFrame(events)


def delay_stakes(epw, flights):
    """Ground delay during each weather GDP and the part taken after weather recovery."""
    fl = flights[(flights["cancelled"] == 0)]
    res = []
    for e in epw[epw["weather"] & epw["start"].notna()].to_dict("records"):
        f = fl[(fl["dest"] == e["ctl"]) & (fl["sched_arr"] >= e["start"]) &
               (fl["sched_arr"] <= e["planned_end_at_end"]) & (fl["act_dep"] <= e["actual_end"])]
        gd = f["dep_delay"].clip(lower=0)
        total = float(gd.sum())
        unnec = 0.0
        if pd.notna(e.get("R")) and e["actual_end"] > e["R"]:
            unnec = float(gd[f["act_dep"] >= e["R"]].sum())
        prem_air = np.nan
        if pd.notna(e.get("R")) and e["actual_end"] < e["R"]:
            a = fl[(fl["dest"] == e["ctl"]) & (fl["act_arr"] >= e["actual_end"]) & (fl["act_arr"] <= e["R"])]
            prem_air = float(a["air_excess"].mean()) if len(a) else np.nan
        interp = bool(pd.notna(e.get("R")) and e.get("bad_at_start") == True)  # noqa: E712 (NaN-safe)
        res.append({"ctl": e["ctl"], "start": e["start"], "interpretable": interp, "n_flights": len(f), "ground_delay_min": total,
                    "unnecessary_min": unnec, "premature_air_excess_min": prem_air})
    return pd.DataFrame(res)


def km_coefficients(obs_by_station, epw, nbins=8, dt_lo=50, dt_hi=70):
    """Kramers-Moyal conditional moments of z (routine METAR, ~1 h) inside weather episodes."""
    pairs = []
    for e in epw[epw["weather"] & epw["start"].notna()].to_dict("records"):
        obs = obs_by_station.get(e["ctl"])
        if obs is None:
            continue
        stop = e["R"] + pd.Timedelta(hours=3) if pd.notna(e.get("R")) else e["actual_end"]
        o = obs[(obs["valid"] >= e["start"]) & (obs["valid"] <= stop) & obs["routine"]]
        if len(o) < 2:
            continue
        z, t = o["z"].to_numpy(), o["valid"].to_numpy()
        dt = (t[1:] - t[:-1]) / np.timedelta64(1, "m")
        ok = (dt >= dt_lo) & (dt <= dt_hi)
        for a, b, d in zip(z[:-1][ok], z[1:][ok], dt[ok]):
            pairs.append({"ep": f"{e['ctl']}_{e['start']}", "z": a, "dz": (b - a) * 60.0 / d})
    p = pd.DataFrame(pairs)
    if len(p) < 50:
        return p, pd.DataFrame()
    p["bin"] = pd.qcut(p["z"], nbins, duplicates="drop")
    rng = np.random.default_rng(3)
    eps_ids = p["ep"].unique()
    rows = []
    for b, g in p.groupby("bin", observed=True):
        c = g["dz"] - g["dz"].mean()
        m1, m2, m4 = g["dz"].mean(), (c ** 2).mean(), (c ** 4).mean()
        bs = []
        for _ in range(200):
            pick = set(rng.choice(eps_ids, len(eps_ids)))
            gg = g[g["ep"].isin(pick)]
            if len(gg) > 5:
                bs.append((gg["dz"].mean(), gg["dz"].var(ddof=0)))
        bs = np.array(bs)
        rows.append({"z_mid": g["z"].median(), "n": len(g), "D1": m1, "D1_lo": np.quantile(bs[:, 0], .025),
                     "D1_hi": np.quantile(bs[:, 0], .975), "D2": m2 / 2, "D2_lo": np.quantile(bs[:, 1], .025) / 2,
                     "D2_hi": np.quantile(bs[:, 1], .975) / 2, "pawula": m4 / (3 * m2 ** 2) if m2 > 0 else np.nan,
                     "share_zero": float((g["dz"] == 0).mean())})
    return p, pd.DataFrame(rows)


BASE_FEATURES = ["z", "dz_1h", "z_min_3h", "n_bad_3h", "ts_3h", "hours_since_start", "hour_local", "month"]


def relapse_model(events, test_year=2025, extra=(), base=True):
    """Out-of-time AUC for relapse within 2 h after the first good observation.
    extra: additional numeric columns (e.g. TAF features); base=False uses only extra + context."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if events.empty:
        return {"status": "no_events"}
    cols = (BASE_FEATURES if base else ["hours_since_start", "hour_local", "month"]) + list(extra)
    X = events[cols].astype(float).copy()
    X["sin_h"], X["cos_h"] = np.sin(2 * np.pi * X["hour_local"] / 24), np.cos(2 * np.pi * X["hour_local"] / 24)
    X = pd.concat([X.drop(columns=["hour_local", "month"]), pd.get_dummies(events["wx_type"], prefix="wx", dtype=float),
                   pd.get_dummies(events["ctl"], prefix="apt", dtype=float)], axis=1).fillna(0.0)
    y = events["relapse"].astype(int).to_numpy()
    tr, te = (events["year"] < test_year).to_numpy(), (events["year"] == test_year).to_numpy()
    out = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "base_rate_train": float(y[tr].mean()) if tr.any() else np.nan,
           "base_rate_test": float(y[te].mean()) if te.any() else np.nan}
    if tr.sum() < 50 or te.sum() < 20 or len(set(y[tr])) < 2 or len(set(y[te])) < 2:
        out["status"] = "insufficient"
        return out
    for name, mdl in [("logit", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                      ("gbm", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300))]:
        mdl.fit(X[tr], y[tr])
        out[f"auc_{name}"] = float(roc_auc_score(y[te], mdl.predict_proba(X[te])[:, 1]))
        # bootstrap CI on test AUC
        rng, bs = np.random.default_rng(5), []
        pr = mdl.predict_proba(X[te])[:, 1]
        yt = y[te]
        for _ in range(500):
            i = rng.integers(0, len(yt), len(yt))
            if len(set(yt[i])) == 2:
                bs.append(roc_auc_score(yt[i], pr[i]))
        out[f"auc_{name}_ci"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    out["status"] = "ok"
    return out


STRATA = {
    # primary, pre-registered on 19 Nov 2026
    "all_weather": None,
    # secondary, declared on 20 Nov 2026 after the smoke run and before the full run: airport METAR
    # (even with the nearby-station ring) misses about half of the convective constraints, so the
    # weather recovery R is only well measured for ceiling/visibility GDPs.
    "ceiling_vis": ["ceiling_vis"],
}


def run_stratum(types, ep, epw, stakes, events, metar):
    """Filter every input to a set of weather types (None = all) and evaluate the criteria."""
    if types is not None:
        ep, epw = ep[ep["wx_type"].isin(types)], epw[epw["wx_type"].isin(types)]
        if len(stakes):
            stakes = stakes.merge(epw[["ctl", "start"]], on=["ctl", "start"])
        if len(events):
            events = events[events["wx_type"].isin(types)]
    _, km = km_coefficients(metar, epw)
    rel = relapse_model(events)
    return evaluate(ep, epw, stakes, km, rel), km


def evaluate(ep, epw, stakes, kmtab, relmod):
    """Apply the pre-registered criteria. Returns a JSON-serialisable summary."""
    C = CRITERIA
    s = {"criteria": C}
    wx = ep[ep["weather"] & ep["start"].notna()]
    per_apt = wx.groupby("ctl").size().sort_values(ascending=False)
    s["episodes_total"] = int(len(ep))
    s["episodes_by_outcome"] = ep["outcome"].value_counts().to_dict()
    s["weather_episodes_by_airport"] = per_apt.to_dict()
    s["q1_pass"] = bool((per_apt >= C["q1_min_weather_episodes"]).sum() >= C["q1_min_airports"])
    cn = wx[wx["outcome"].isin(["cnx", "expired"])]
    s["share_early"] = float(cn["early"].mean()) if len(cn) else np.nan
    s["median_slack_early_h"] = float(cn.loc[cn["early"], "slack_h"].median()) if cn["early"].any() else np.nan
    s["share_early_by_airport"] = cn.groupby("ctl")["early"].mean().round(3).to_dict()
    if len(stakes):
        st = stakes[stakes["interpretable"]] if "interpretable" in stakes else stakes
        s["stakes_interpretable_episodes"] = int(len(st))
        tot, un = st["ground_delay_min"].sum(), st["unnecessary_min"].sum()
        s["ground_delay_hours"] = float(tot / 60)
        s["unnecessary_hours"] = float(un / 60)
        s["unnecessary_share"] = float(un / tot) if tot > 0 else np.nan
        s["premature_air_excess_min_mean"] = float(stakes["premature_air_excess_min"].mean())
    else:
        s["unnecessary_share"] = np.nan
    s["q2_pass"] = bool(s["share_early"] >= C["q2_min_share_early"] and
                        s["median_slack_early_h"] >= C["q2_min_median_slack_h"] and
                        (s.get("unnecessary_share", 0) or 0) >= C["q2_min_unnecessary_share"])
    w = epw[epw["weather"] & epw["start"].notna()] if "R" in epw else epw.iloc[0:0]
    s["share_bad_at_start"] = float(w["bad_at_start"].astype("boolean").fillna(False).astype(bool).mean()) if len(w) else np.nan
    s["share_bad_at_start_by_type"] = w.groupby("wx_type")["bad_at_start"].apply(
        lambda x: float(x.astype("boolean").fillna(False).astype(bool).mean())).round(3).to_dict() if len(w) else {}
    # weather recovery is only interpretable when the episode started in bad weather
    w = w[w["bad_at_start"].astype("boolean").fillna(False).astype(bool)]
    s["share_with_R"] = float(w["R"].notna().mean()) if len(w) else np.nan
    s["relapse_after_R"] = float(w["relapse_R"].mean()) if "relapse_R" in w and w["relapse_R"].notna().any() else np.nan
    for k in (1, 2, 3):
        if f"relapse_k{k}" in w:
            s[f"relapse_k{k}"] = float(w[f"relapse_k{k}"].mean())
            s[f"median_saving_k{k}_h"] = float(w[f"saving_k{k}_h"].median())
    # bins below the saturation level of z (ceiling 3000 ft / visibility 10 mi): ln(3)
    kb = kmtab[kmtab["z_mid"] < np.log(3.0)] if len(kmtab) else kmtab
    d2_pos = bool(len(kb) and (kb["D2_lo"] > 0).all())
    s["km_D2_positive_all_bins"] = d2_pos
    s["km_pawula_median"] = float(kmtab["pawula"].median()) if len(kmtab) else np.nan
    s["q3_pass"] = bool((s["relapse_after_R"] or 0) >= C["q3_min_relapse_share"] and d2_pos)
    lagged = w[w["lag_h"] > 0] if "lag_h" in w else w.iloc[0:0]
    s["share_cancel_after_R"] = float((w["lag_h"] > 0).mean()) if len(w) and "lag_h" in w else np.nan
    s["share_cancel_before_R"] = float((w["lag_h"] < 0).mean()) if len(w) and "lag_h" in w else np.nan
    s["median_lag_h"] = float(lagged["lag_h"].median()) if len(lagged) else np.nan
    s["relapse_model"] = relmod
    best_auc = max([relmod.get("auc_logit", np.nan), relmod.get("auc_gbm", np.nan)], key=lambda v: -1 if np.isnan(v) else v)
    s["q4_best_auc"] = float(best_auc)
    s["q4_pass"] = bool(best_auc >= C["q4_min_auc"] and (s["median_lag_h"] or 0) >= C["q4_min_median_lag_h"])
    if not s["q1_pass"]:
        verdict = "NO_GO_DATA"
    elif not s["q2_pass"]:
        verdict = "NO_GO_STAKES"
    elif not s["q3_pass"]:
        verdict = "NO_GO_DETERMINISTIC"
    elif not s["q4_pass"]:
        verdict = "REFORMULATE_FIXED_RULE_SUFFICES"
    else:
        verdict = "GO"
    s["verdict"] = verdict
    return clean_json(s)


def clean_json(o):
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if o is None or isinstance(o, (int, str)):
        return o
    return str(o)


# ----------------------------------------------------------------------------- TAF
TAF_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/taf.py"
TAF_FEATURES = ["taf_bad_now", "taf_bad_2h", "taf_tempo_bad_2h", "taf_z_min_2h", "taf_hours_to_good",
                "taf_age_h", "taf_amd"]


def fetch_taf(root, station, years):
    root = Path(root)
    session = make_session()
    frames = []
    for y in years:
        path = root / "raw" / "taf" / f"{station}_{y}.csv"
        if not path.exists():
            q = [("station", station), ("sts", f"{y}-01-01T00:00Z"), ("ets", f"{y + 1}-01-01T00:00Z"), ("fmt", "csv")]
            r = session.get(TAF_URL + "?" + urlencode(q), timeout=(20, 300))
            r.raise_for_status()
            if "raw" not in r.text.splitlines()[0]:
                raise RuntimeError(f"Respuesta TAF inesperada para {station} {y}: {r.text[:200]}")
            atomic_write(path, r.text)
            time.sleep(1.0)
        frames.append(pd.read_csv(path, low_memory=False))
    return taf_groups(pd.concat(frames, ignore_index=True))


VIS_RE = re.compile(r"(?<![\d/])(?:(\d+)\s+)?(P)?(\d+)(?:/(\d+))?SM\b")
CLD_RE = re.compile(r"\b(BKN|OVC|VV)(\d{3})(CB|TCU)?\b")
WIND_RE = re.compile(r"\b(?:\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT\b")
SPAN_RE = re.compile(r"\b(\d{2})(\d{2})/(\d{2})(\d{2})\b")


def parse_taf_group(raw):
    """Weather of one TAF forecast group from its raw text. Missing elements -> None."""
    raw = str(raw)
    head = raw.strip().split()
    kind = "base"
    if head and head[0].startswith("FM"):
        kind = "fm"
    elif head and head[0] in ("TEMPO", "BECMG"):
        kind = head[0].lower()
    elif head and head[0].startswith("PROB"):
        kind = "prob"
    vis = None
    m = VIS_RE.search(raw)
    if m:
        whole, plus, num, den = m.groups()
        v = float(num) / float(den) if den else float(num)
        vis = v + (float(whole) if whole else 0.0)
        if plus:
            vis = max(vis, 6.0)
    ceil, cb = None, False
    for c, h, t in CLD_RE.findall(raw):
        ceil = min(ceil, int(h) * 100) if ceil is not None else int(h) * 100
        cb = cb or bool(t)
    if ceil is None and re.search(r"\b(SKC|NSC|FEW\d{3}|SCT\d{3}|CLR)\b", raw):
        ceil = 12000
    ts = bool(re.search(r"(?<![A-Z])[+-]?(?:VC)?TS", raw)) or cb
    sknt = gust = None
    m = WIND_RE.search(raw)
    if m:
        sknt = int(m.group(1))
        gust = int(m.group(2)) if m.group(2) else None
    return {"kind": kind, "vis": vis, "ceil": ceil, "ts": ts, "sknt": sknt, "gust": gust,
            "amd": " AMD " in f" {raw} "}


def taf_groups(df):
    """One row per forecast group with start/end (UTC), parsed weather and badness."""
    df = df.copy()
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    df["fx_valid"] = pd.to_datetime(df["fx_valid"], utc=True)
    endcol = next((c for c in ["fx_valid_end", "end_valid", "fx_end", "valid_end"] if c in df), None)
    parsed = pd.DataFrame([parse_taf_group(r) for r in df["raw"]], index=df.index)
    g = pd.concat([df[["station", "valid", "fx_valid", "raw"] + ([endcol] if endcol else [])], parsed], axis=1)
    g["end"] = pd.to_datetime(g[endcol], utc=True) if endcol else pd.Series(pd.NaT, index=g.index, dtype="datetime64[ns, UTC]")
    out = []
    for (_, iss), h in g.sort_values(["valid", "fx_valid"]).groupby(["station", "valid"]):
        h = h.copy()
        prev = h["kind"].isin(["base", "fm", "becmg"])
        base = h[h["kind"] == "base"]
        taf_end = iss + pd.Timedelta(hours=30)
        if len(base):
            m = SPAN_RE.search(str(base["raw"].iloc[0]))
            if m:
                e = resolve_day_time(m.group(3), f"{int(m.group(4)) % 24:02d}00", iss.to_pydatetime())
                if m.group(4) == "24":
                    e = e + timedelta(days=1)
                taf_end = pd.Timestamp(e)
        starts = h.loc[prev, "fx_valid"].tolist() + [taf_end]
        h.loc[prev, "end"] = h.loc[prev, "end"].fillna(pd.Series(starts[1:], index=h.index[prev]))
        for i in h.index[~prev]:
            if pd.isna(h.at[i, "end"]):
                m = SPAN_RE.search(str(h.at[i, "raw"]))
                h.at[i, "end"] = (pd.Timestamp(resolve_day_time(m.group(3), f"{int(m.group(4)) % 24:02d}00", iss.to_pydatetime()))
                                  + (pd.Timedelta(days=1) if m.group(4) == "24" else pd.Timedelta(0))) if m else h.at[i, "fx_valid"] + pd.Timedelta(hours=4)
        h["amd_issue"] = bool(h["amd"].any())
        # prevailing groups inherit missing elements from the previous prevailing group (BECMG/FM semantics)
        last = {"vis": 10.0, "ceil": 12000, "sknt": 5, "gust": None}
        for i in h.index[prev]:
            for k in ("vis", "ceil", "sknt"):
                if h.at[i, k] is None or (isinstance(h.at[i, k], float) and np.isnan(h.at[i, k])):
                    h.at[i, k] = last[k]
                last[k] = h.at[i, k]
        out.append(h)
    g = pd.concat(out, ignore_index=True)
    vis = pd.to_numeric(g["vis"], errors="coerce")
    ceil = pd.to_numeric(g["ceil"], errors="coerce")
    gust = pd.to_numeric(g["gust"], errors="coerce")
    sknt = pd.to_numeric(g["sknt"], errors="coerce")
    g["bad"] = (ceil < 3000) | (vis < 5) | g["ts"] | (gust >= 30) | (sknt >= 25)
    g["z"] = np.minimum(np.log(ceil.fillna(12000).clip(50, 12000) / 1000.0), np.log(vis.fillna(10).clip(0.1, 10) / 3.0))
    return g[["station", "valid", "fx_valid", "end", "kind", "vis", "ceil", "ts", "sknt", "gust", "bad", "z",
              "amd_issue", "raw"]]


def taf_features(groups, t0, horizon_h=2.0, max_age_h=12.0):
    """Features of the latest TAF issued at or before t0 (non-anticipative)."""
    g = groups[(groups["valid"] <= t0) & (groups["valid"] >= t0 - pd.Timedelta(hours=max_age_h))]
    nan = {k: np.nan for k in TAF_FEATURES}
    if g.empty:
        return nan
    iss = g["valid"].max()
    g = g[g["valid"] == iss]
    prev = g[g["kind"].isin(["base", "fm", "becmg"])].sort_values("fx_valid")
    alt = g[g["kind"].isin(["tempo", "prob"])]
    t1 = t0 + pd.Timedelta(hours=horizon_h)
    now = prev[prev["fx_valid"] <= t0]
    cur = now.iloc[-1] if len(now) else (prev.iloc[0] if len(prev) else None)
    win = prev[(prev["fx_valid"] < t1) & (prev["end"] > t0)]
    if cur is not None and cur.name not in win.index:
        win = pd.concat([win, cur.to_frame().T])
    tw = alt[(alt["fx_valid"] < t1) & (alt["end"] > t0)]
    later = prev[(prev["fx_valid"] > t0) & ~prev["bad"].astype(bool)]
    if cur is not None and not bool(cur["bad"]):
        to_good = 0.0
    elif len(later):
        to_good = (later["fx_valid"].iloc[0] - t0).total_seconds() / 3600
    else:
        to_good = 12.0
    return {"taf_bad_now": float(bool(cur["bad"])) if cur is not None else np.nan,
            "taf_bad_2h": float(win["bad"].astype(bool).any()) if len(win) else np.nan,
            "taf_tempo_bad_2h": float(tw["bad"].astype(bool).any()) if len(tw) else 0.0,
            "taf_z_min_2h": float(pd.to_numeric(win["z"]).min()) if len(win) else np.nan,
            "taf_hours_to_good": float(min(to_good, 12.0)),
            "taf_age_h": (t0 - iss).total_seconds() / 3600,
            "taf_amd": float(bool(g["amd_issue"].iloc[0]))}


def add_taf(events, taf_by_station):
    rows = []
    for e in events.to_dict("records"):
        g = taf_by_station.get(e["ctl"])
        rows.append(taf_features(g, pd.Timestamp(e["t0"])) if g is not None else {k: np.nan for k in TAF_FEATURES})
    out = pd.concat([events.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["taf_missing"] = out["taf_age_h"].isna().astype(float)
    return out


# Q4' (declared 20 Nov 2026 after the full run, before any TAF data were downloaded)
Q4P_MIN_AUC = 0.65


def q4_prime(events_taf):
    """Same events, same models and same out-of-time split as Q4, with TAF features added."""
    extra = TAF_FEATURES + ["taf_missing"]
    res = {"criterion_auc": Q4P_MIN_AUC, "n_events": int(len(events_taf)),
           "taf_coverage": float(1 - events_taf["taf_missing"].mean()) if len(events_taf) else np.nan,
           "metar_only": relapse_model(events_taf),
           "metar_taf": relapse_model(events_taf, extra=extra),
           "taf_only": relapse_model(events_taf, extra=extra, base=False)}
    best = [res["metar_taf"].get(k, np.nan) for k in ("auc_logit", "auc_gbm")]
    best = [b for b in best if b is not None and not np.isnan(b)]
    res["best_auc_metar_taf"] = float(max(best)) if best else np.nan
    res["q4_prime_pass"] = bool(best and max(best) >= Q4P_MIN_AUC)
    if res["metar_taf"].get("status") != "ok":
        res["verdict"] = "INSUFFICIENT_DATA"
    else:
        res["verdict"] = "GO" if res["q4_prime_pass"] else "NO_GO_CLOSE_STOPPING_PAPER"
    return clean_json(res)


# ----------------------------------------------------------------------------- figures
def make_figures(ep, epw, kmtab, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    wx = ep[ep["weather"] & ep["outcome"].isin(["cnx", "expired"])]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    a = ax[0, 0]
    a.hist(wx.loc[wx["outcome"] == "cnx", "slack_h"].clip(-2, 12), bins=56, color="#4C72B0")
    a.axvline(EARLY_SLACK_H, color="k", ls="--", lw=0.8)
    a.set(title="Holgura al cancelar (fin programado − cancelación), GDP por clima", xlabel="horas", ylabel="episodios")
    a = ax[0, 1]
    if "lag_h" in epw:
        w = epw[epw["weather"] & epw["lag_h"].notna()]
        a.hist(w["lag_h"].clip(-6, 8), bins=56, color="#DD8452")
        a.axvline(0, color="k", ls="--", lw=0.8)
    a.set(title="Fin real del GDP − recuperación meteorológica R", xlabel="horas (>0: terminó después de R)")
    a = ax[1, 0]
    if "R" in epw:
        w = epw[epw["weather"] & epw["bad_at_start"].astype("boolean").fillna(False).astype(bool)]
        for typ, g in w.groupby("wx_type"):
            if len(g) < 5:
                continue
            ttr = ((g["R"] - g["start"]).dt.total_seconds() / 3600)
            ttr = ttr.fillna(np.inf).sort_values().to_numpy()
            grid = np.linspace(0, 16, 161)
            a.step(grid, [(ttr > x).mean() for x in grid], where="post", label=f"{typ} (n={len(g)})")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    a.set(title="Supervivencia del tiempo hasta la recuperación R", xlabel="horas desde el inicio del GDP", ylabel="P(T > t)")
    a = ax[1, 1]
    if len(kmtab):
        a.errorbar(kmtab["z_mid"], kmtab["D1"], yerr=[kmtab["D1"] - kmtab["D1_lo"], kmtab["D1_hi"] - kmtab["D1"]],
                   fmt="o-", label="D1 (deriva)")
        a.errorbar(kmtab["z_mid"], kmtab["D2"], yerr=[kmtab["D2"] - kmtab["D2_lo"], kmtab["D2_hi"] - kmtab["D2"]],
                   fmt="s-", label="D2 (difusión)")
        a.axhline(0, color="k", lw=0.6)
        a.axvline(np.log(3.0), color="grey", ls=":", lw=0.8)
        a.legend(fontsize=8)
    a.set(title="Coeficientes de Kramers-Moyal del estado z (METAR, Δt ≈ 1 h)", xlabel="z", ylabel="por hora")
    fig.tight_layout()
    path = outdir / "gdp_feasibility.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- stage 2: policy replay
# Pre-registered 20 Nov 2026 (gdp_stopping/README.md, "Etapa 2") before this code was written.
REPLAY = {"H_floor": 15.0, "w": 2.0, "w_grid": [1.5, 2.0, 3.0], "H_extra": [15.0, 30.0], "test_year": 2025,
          "risk_lo_min": 30, "risk_hi_min": 150, "k_grid": [1, 2, 3, 4], "n_boot": 2000}


class TafIndex:
    """Fast lookup of the latest TAF issuance at or before t (non-anticipative)."""

    def __init__(self, groups, max_age_h=12.0):
        self.by = {k: v for k, v in groups.groupby("valid")}
        self.iss = pd.DatetimeIndex(sorted(self.by))
        self.max_age = pd.Timedelta(hours=max_age_h)

    def features(self, t0):
        i = self.iss.searchsorted(t0, side="right") - 1
        if i < 0 or t0 - self.iss[i] > self.max_age:
            return {k: np.nan for k in TAF_FEATURES}
        return taf_features(self.by[self.iss[i]], t0)


def replay_episodes(epw):
    """Interpretable weather GDPs ended by a cancellation, with planned end = last program advisory."""
    e = epw[epw["weather"] & epw["start"].notna() & (epw["outcome"] == "cnx")].copy()
    e = e[e["bad_at_start"].astype("boolean").fillna(False).astype(bool)]
    e["planned_end"] = pd.to_datetime(e["current_end"], utc=True)
    e = e[e["planned_end"] > e["start"]]
    e["C"] = e["actual_end"].where(e["actual_end"] <= e["planned_end"], e["planned_end"])
    e["eid"] = e["ctl"] + "_" + e["start"].dt.strftime("%Y%m%dT%H%M")
    e["year"] = e["start"].dt.year
    return e.reset_index(drop=True)


def _episode_obs(obs, e, pad_h=3):
    state = "good_conv" if (e["wx_type"] == "thunderstorm" and "good_conv" in obs) else "good"
    o = obs[(obs["valid"] >= e["start"] - pd.Timedelta(hours=pad_h)) &
            (obs["valid"] <= e["planned_end"] + pd.Timedelta(hours=pad_h))]
    return o.assign(good=o[state].astype(bool))


def build_epochs(eps, metar, taf_index):
    """One row per METAR observation inside each episode: state, TAF features and the risk label
    (any bad observation in (t + 30 min, t + 150 min])."""
    lo, hi = pd.Timedelta(minutes=REPLAY["risk_lo_min"]), pd.Timedelta(minutes=REPLAY["risk_hi_min"])
    rows = []
    for e in eps.to_dict("records"):
        obs = metar.get(e["ctl"])
        if obs is None:
            continue
        full = _episode_obs(obs, e)
        inside = full[(full["valid"] >= e["start"]) & (full["valid"] <= e["planned_end"])]
        run = 0
        tafi = taf_index.get(e["ctl"]) if taf_index else None
        t_all, g_all = to_min(full["valid"]), full["good"].to_numpy()
        for t, good in zip(inside["valid"], inside["good"]):
            run = run + 1 if good else 0
            f = state_features(full, t, e["start"])
            f.update(tafi.features(t) if tafi is not None else {k: np.nan for k in TAF_FEATURES})
            tm = to_min(t)
            win = (t_all > tm + lo / pd.Timedelta(minutes=1)) & (t_all <= tm + hi / pd.Timedelta(minutes=1))
            f.update({"eid": e["eid"], "ctl": e["ctl"], "year": e["year"], "wx_type": e["wx_type"], "t": t,
                      "good_now": float(good), "run_good": run,
                      "hour_local": t.tz_convert(TZ.get(e["ctl"], "UTC")).hour, "month": t.month,
                      "y_bad": float((~g_all[win]).any()) if win.any() else np.nan})
            rows.append(f)
    ep = pd.DataFrame(rows)
    if len(ep):
        ep["taf_missing"] = ep["taf_age_h"].isna().astype(float)
    return ep


RISK_NUM = ["z", "dz_1h", "z_min_3h", "n_bad_3h", "ts_3h", "hours_since_start", "good_now", "run_good"] + \
    TAF_FEATURES + ["taf_missing"]


def _risk_X(ep, columns=None):
    X = ep[RISK_NUM].astype(float).copy()
    X["sin_h"], X["cos_h"] = np.sin(2 * np.pi * ep["hour_local"] / 24), np.cos(2 * np.pi * ep["hour_local"] / 24)
    X = pd.concat([X, pd.get_dummies(ep["wx_type"], prefix="wx", dtype=float),
                   pd.get_dummies(ep["ctl"], prefix="apt", dtype=float)], axis=1).fillna(0.0)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def fit_risk(epochs, test_year):
    """GBM risk model. Train epochs get cross-fitted predictions (5 folds by episode) for tuning;
    test epochs get predictions from a model fitted on all training epochs."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    ep = epochs[epochs["y_bad"].notna()].copy()
    tr, te = ep["year"] < test_year, ep["year"] == test_year
    X = _risk_X(ep)
    y = ep["y_bad"].astype(int).to_numpy()
    mk = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300)
    p = np.full(len(ep), np.nan)
    idx_tr = np.where(tr)[0]
    for a, b in GroupKFold(5).split(idx_tr, groups=ep["eid"].to_numpy()[idx_tr]):
        m = mk().fit(X.iloc[idx_tr[a]], y[idx_tr[a]])
        p[idx_tr[b]] = m.predict_proba(X.iloc[idx_tr[b]])[:, 1]
    m = mk().fit(X[tr], y[tr])
    p[np.where(te)[0]] = m.predict_proba(X[te])[:, 1]
    ep["p_bad"] = p
    info = {"n_epochs_train": int(tr.sum()), "n_epochs_test": int(te.sum()),
            "auc_crossfit_train": float(roc_auc_score(y[tr], p[tr])) if len(set(y[tr])) == 2 else None,
            "auc_test": float(roc_auc_score(y[te], p[te])) if te.any() and len(set(y[te])) == 2 else None}
    return ep, info


def program_flights(eps, flights, metar):
    """Program flights per episode with GDP-attributable ground delay g and bad weather at arrival."""
    fl = flights[(flights["cancelled"] == 0) & flights["sched_arr"].notna()]
    out = []
    for e in eps.to_dict("records"):
        f = fl[(fl["dest"] == e["ctl"]) & (fl["sched_arr"] >= e["start"]) & (fl["sched_arr"] <= e["planned_end"])].copy()
        if f.empty:
            continue
        f["g"] = np.minimum(f["dep_delay"].fillna(0), f["nas_delay"].fillna(0)).clip(lower=0)
        o = _episode_obs(metar[e["ctl"]], e)[["valid", "good"]].sort_values("valid")
        f = pd.merge_asof(f.sort_values("sched_arr"), o.rename(columns={"valid": "sched_arr"}), on="sched_arr",
                          direction="backward", tolerance=pd.Timedelta("90min"))
        f["bad_arr"] = ~f["good"].astype("boolean").fillna(True).astype(bool)
        f["eid"] = e["eid"]
        out.append(f[["eid", "sched_dep", "act_dep", "sched_arr", "g", "bad_arr"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["eid"])


EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def to_min(x):
    """Minutes since epoch for a Timestamp or a tz-aware Series (independent of datetime resolution)."""
    if isinstance(x, pd.Series):
        return ((x.dt.tz_convert("UTC") - EPOCH) / pd.Timedelta(minutes=1)).to_numpy(float)
    return float((pd.Timestamp(x).tz_convert("UTC") - EPOCH) / pd.Timedelta(minutes=1))


def episode_arrays(eps, pf):
    """Per-episode numpy arrays for fast cost evaluation (times in minutes since epoch)."""
    arr = {}
    groups = {k: v for k, v in pf.groupby("eid")} if len(pf) else {}
    for e in eps.to_dict("records"):
        f = groups.get(e["eid"])
        if f is None:
            continue
        C = to_min(e["C"])
        dep, g = to_min(f["act_dep"]), f["g"].to_numpy(float)
        last = (dep > C - 60) & (dep <= C)
        gbar = float(g[last].mean()) if last.any() else (float(g[dep <= C].mean()) if (dep <= C).any() else 0.0)
        arr[e["eid"]] = {"C": C, "end": to_min(e["planned_end"]), "dep": dep, "sdep": to_min(f["sched_dep"]),
                         "sarr": to_min(f["sched_arr"]), "g": g, "bad": f["bad_arr"].to_numpy(bool), "gbar": gbar}
    return arr


def net_saving(a, tau, H, w):
    """Ground-equivalent minutes saved by cancelling at tau (minutes since epoch) relative to the FAA."""
    C, dep, sdep, g = a["C"], a["dep"], a["sdep"], a["g"]
    tau = min(tau, a["end"])
    if tau < C:
        held = dep > tau
        save = np.minimum(g[held], np.clip(dep[held] - np.maximum(tau, sdep[held]), 0, None)).sum()
        extra = 0.0
    else:
        save, extra = 0.0, a["gbar"] * ((dep > C) & (dep <= tau)).sum()
    exposure = lambda x: int((a["bad"] & (a["sarr"] > x) & (a["sarr"] <= a["end"])).sum())
    return float(save - extra - w * H * (exposure(tau) - exposure(C))), float(save), float(extra), exposure(tau) - exposure(C)


def policy_times(epochs_e, rule, end_min):
    """First decision epoch satisfying rule (boolean Series aligned to epochs_e); else planned end."""
    hit = epochs_e.loc[rule.to_numpy(bool), "t"]
    return to_min(hit.iloc[0]) if len(hit) else end_min


def calibrate_H(eps, flights, metar):
    """Extra airborne minutes of arrivals in bad weather after an FAA cancellation, minus the baseline
    of arrivals in good weather outside any GDP. Bootstrap CI over episodes."""
    # diverted flights have no actual arrival time: they cannot be matched to the weather at arrival
    fl = flights[(flights["cancelled"] == 0) & flights["air_excess"].notna() & flights["act_arr"].notna()]
    per_ep = []
    for e in eps.to_dict("records"):
        o = _episode_obs(metar[e["ctl"]], e)[["valid", "good"]]
        f = fl[(fl["dest"] == e["ctl"]) & (fl["act_arr"] > e["C"]) & (fl["act_arr"] <= e["planned_end"] + pd.Timedelta(hours=2))]
        if f.empty:
            continue
        f = pd.merge_asof(f.sort_values("act_arr"), o.rename(columns={"valid": "act_arr"}), on="act_arr",
                          direction="backward", tolerance=pd.Timedelta("90min"))
        b = f[~f["good"].astype("boolean").fillna(True).astype(bool)]
        if len(b):
            per_ep.append((b["air_excess"].sum(), len(b)))
    base = []
    for a, obs in metar.items():
        f = fl[fl["dest"] == a]
        if f.empty:
            continue
        g = eps[eps["ctl"] == a]
        inside = np.zeros(len(f), bool)
        t = to_min(f["act_arr"])
        for s0, c in zip(g["start"], g["C"]):
            inside |= (t >= to_min(s0)) & (t <= to_min(c) + 120)
        f = f[~inside]
        o = obs[["valid", "good"]].sort_values("valid")
        f = pd.merge_asof(f.sort_values("act_arr"), o.rename(columns={"valid": "act_arr"}), on="act_arr",
                          direction="backward", tolerance=pd.Timedelta("90min"))
        base.append(f.loc[f["good"].astype("boolean").fillna(False).astype(bool), "air_excess"])
    base = pd.concat(base) if base else pd.Series(dtype=float)
    if not per_ep or base.empty:
        return {"H": np.nan, "ci": [np.nan, np.nan], "n_episodes": len(per_ep), "baseline": np.nan}
    s, n = np.array(per_ep).T
    b0 = float(base.mean())
    rng = np.random.default_rng(11)
    bs = [s[i].sum() / n[i].sum() - b0 for i in (rng.integers(0, len(s), len(s)) for _ in range(1000))]
    return {"H": float(s.sum() / n.sum() - b0), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "n_episodes": int(len(s)), "n_arrivals": int(n.sum()), "baseline": b0}


def evaluate_policies(eps, epochs, arrays, H, w, test_year):
    """Tune k, TAF variant and theta on training years at (H, w); evaluate on the test year."""
    ep_by = {k: v.sort_values("t") for k, v in epochs.groupby("eid")}
    ids = [i for i in eps["eid"] if i in ep_by and i in arrays]
    year = eps.set_index("eid")["year"]
    tr = [i for i in ids if year[i] < test_year]
    te = [i for i in ids if year[i] == test_year]

    def run(rule_fn, idlist):
        return np.array([net_saving(arrays[i], policy_times(ep_by[i], rule_fn(ep_by[i]), arrays[i]["end"]), H, w)[0]
                         for i in idlist])

    rules = {f"k{k}": (lambda kk: (lambda d: d["run_good"] >= kk))(k) for k in REPLAY["k_grid"]}
    rules["taf_A"] = lambda d: (d["good_now"] == 1) & (d["taf_bad_2h"] == 0)
    rules["taf_B"] = lambda d: (d["taf_bad_now"] == 0) & (d["taf_bad_2h"] == 0)
    p_tr = epochs.loc[epochs["eid"].isin(tr), "p_bad"].dropna()
    thetas = np.unique(np.quantile(p_tr, np.linspace(0.02, 0.6, 30))) if len(p_tr) else np.array([])
    for th in thetas:
        rules[f"learned_{th:.4f}"] = (lambda tt: (lambda d: d["p_bad"] < tt))(th)
    train_tot = {name: run(fn, tr).sum() for name, fn in rules.items()}
    pick = lambda prefix: max([n for n in rules if n.startswith(prefix)], key=lambda n: train_tot[n])
    chosen = {"fixed": pick("k"), "taf": pick("taf_"), "learned": pick("learned_")}
    test = {role: run(rules[name], te) for role, name in chosen.items()}
    test["faa"] = np.zeros(len(te))
    return {"chosen": chosen, "train_total_h": {k: float(v / 60) for k, v in train_tot.items() if not k.startswith("learned_")} |
            {"learned_best": float(train_tot[chosen["learned"]] / 60)}, "test": test, "test_ids": te}


def boot_ci(x, n_boot, seed=7):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    if len(x) == 0:
        return [np.nan, np.nan]
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].sum(1)
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def replay_verdict(eps, epochs, arrays, Hcal):
    R = REPLAY
    H0 = max(Hcal if Hcal == Hcal else 0.0, R["H_floor"])
    main = evaluate_policies(eps, epochs, arrays, H0, R["w"], R["test_year"])
    t = main["test"]
    res = {"H_calibrated": Hcal, "H_central": H0, "w_central": R["w"], "n_test_episodes": len(main["test_ids"]),
           "chosen": main["chosen"], "train_total_h": main["train_total_h"]}
    for k, v in t.items():
        res[f"test_total_h_{k}"] = float(v.sum() / 60)
        res[f"test_ci_h_{k}"] = [c / 60 for c in boot_ci(v, R["n_boot"])]
    d_fixed, d_taf = t["learned"] - t["fixed"], t["learned"] - t["taf"]
    res["diff_learned_fixed_h"], res["diff_learned_fixed_ci"] = float(d_fixed.sum() / 60), [c / 60 for c in boot_ci(d_fixed, R["n_boot"])]
    res["diff_learned_taf_h"], res["diff_learned_taf_ci"] = float(d_taf.sum() / 60), [c / 60 for c in boot_ci(d_taf, R["n_boot"])]
    res["S1"] = bool(res["test_ci_h_learned"][0] > 0)
    res["S2"] = bool(res["diff_learned_fixed_ci"][0] > 0)
    res["S3"] = bool(res["diff_learned_taf_ci"][0] > 0)
    grid = []
    Hs = sorted({round(max(Hcal, 0.0), 2) if Hcal == Hcal else 0.0, *R["H_extra"]})
    for H in Hs:
        for w in R["w_grid"]:
            r = evaluate_policies(eps, epochs, arrays, H, w, R["test_year"])["test"]["learned"]
            ci = boot_ci(r, R["n_boot"])
            grid.append({"H": H, "w": w, "total_h": float(r.sum() / 60), "ci_h": [c / 60 for c in ci], "pass": bool(ci[0] > 0)})
    res["robustness"] = grid
    res["S4"] = bool(all(g["pass"] for g in grid))
    # Clarified 20 Nov 2026 before any real-data run: S1 and S4 without S2 (a fixed rule does as well)
    # is also GO_EMPIRICAL (gain over the FAA, no room for a state-dependent method).
    if not (res["S1"] and res["S4"]):
        res["verdict"] = "NO_GO"
    elif res["S2"] and res["S3"]:
        res["verdict"] = "GO_METHOD"
    else:
        res["verdict"] = "GO_EMPIRICAL"
    return clean_json(res)


def policy_components(eps, epochs, arrays, chosen_rules, H, w, test_year):
    """Descriptive: ground saved, extra ground, exposure change and timing vs FAA for chosen policies."""
    ep_by = {k: v.sort_values("t") for k, v in epochs.groupby("eid")}
    year = eps.set_index("eid")["year"]
    rows = []
    for i in [x for x in eps["eid"] if x in ep_by and x in arrays and year[x] == test_year]:
        a = arrays[i]
        for name, fn in chosen_rules.items():
            tau = policy_times(ep_by[i], fn(ep_by[i]), a["end"])
            net, save, extra, dexp = net_saving(a, tau, H, w)
            rows.append({"eid": i, "policy": name, "tau_minus_C_h": (min(tau, a["end"]) - a["C"]) / 60,
                         "net_min": net, "save_min": save, "extra_min": extra, "d_exposure": dexp})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage 2b: queue-based cost
# Pre-registered 21 Nov 2026 (README, "Etapa 2b") before this code was written.
REPLAY_Q = {"w": 2.0, "kappa": 1.0, "w_grid": [1.5, 2.0, 3.0], "kappa_grid": [0.8, 1.0, 1.2],
            "pre_h": 1.0, "post_h": 3.0, "drain_h": 8.0, "bin_min": 15, "nominal_q": 0.9}
PLAN_KINDS = ("gdp", "revision", "extension", "compression")


def parse_rates(txt):
    try:
        return [int(x) for x in str(txt).split("/") if x.strip().isdigit()]
    except Exception:
        return []


def program_rate_maps(adv, eps):
    """Hourly FAA program rates per episode: each program advisory (issued between the episode's
    first advisory and its cancellation) sets rates hour by hour from its arrival window start;
    later advisories overwrite earlier ones."""
    a = adv[adv["kind"].isin(PLAN_KINDS) & adv["program_rate"].notna()].copy()
    for c in ["sig_utc", "arr_start", "period_start"]:
        a[c] = pd.to_datetime(a[c], utc=True)
    a["t_rate"] = a["arr_start"].fillna(a["period_start"])
    by = {k: v.sort_values("sig_utc") for k, v in a.groupby("ctl")}
    maps = {}
    for e in eps.to_dict("records"):
        g = by.get(e["ctl"])
        if g is None:
            continue
        lo = pd.Timestamp(e["issue_utc"]) - pd.Timedelta(minutes=5) if pd.notna(e.get("issue_utc")) else pd.Timestamp(e["start"]) - pd.Timedelta(hours=3)
        g = g[(g["sig_utc"] >= lo) & (g["sig_utc"] <= pd.Timestamp(e["C"]) + pd.Timedelta(minutes=5))]
        m = {}
        for r in g.itertuples():
            rates = parse_rates(r.program_rate)
            if not rates or pd.isna(r.t_rate):
                continue
            h0 = to_min(pd.Timestamp(r.t_rate).floor("h"))
            for k, v in enumerate(rates):
                m[h0 + 60 * k] = v
        if m:
            maps[e["eid"]] = m
    return maps


def airport_capacity(flights, metar, ep_all, adv):
    """Nominal BTS arrival rate (p90 of hourly arrivals in good weather outside GDPs) and the BTS share
    (nominal BTS rate / maximum FAA program rate observed at the airport)."""
    out = {}
    a = adv[adv["kind"].isin(PLAN_KINDS)]
    for apt, obs in metar.items():
        f = flights[(flights["dest"] == apt) & (flights["cancelled"] == 0) & flights["act_arr"].notna()]
        if f.empty:
            continue
        hours = f["act_arr"].dt.floor("h")
        cnt = hours.value_counts()
        cnt = cnt[cnt.index.notna()]
        hm = to_min(pd.Series(cnt.index))
        inside = np.zeros(len(hm), bool)
        g = ep_all[(ep_all["ctl"] == apt) & ep_all["start"].notna()]
        for s0, c in zip(g["start"], g["actual_end"]):
            inside |= (hm >= to_min(s0) - 60) & (hm <= to_min(c) + 120)
        o = obs[["valid", "good"]].sort_values("valid")
        hh = pd.DataFrame({"valid": pd.Series(cnt.index).sort_values().to_numpy()})
        hh["valid"] = pd.to_datetime(hh["valid"], utc=True)
        good = pd.merge_asof(_ns(hh), _ns(o), on="valid", direction="backward", tolerance=pd.Timedelta("90min"))["good"]
        good = good.astype("boolean").fillna(False).astype(bool).to_numpy()
        order = np.argsort(hm)
        sel = (~inside[order]) & good
        vals = cnt.to_numpy()[order][sel]
        nominal = float(np.quantile(vals, REPLAY_Q["nominal_q"])) if len(vals) >= 50 else float(np.quantile(cnt.to_numpy(), REPLAY_Q["nominal_q"]))
        rates = [max(parse_rates(x) or [0]) for x in a.loc[a["ctl"] == apt, "program_rate"]]
        maxrate = float(max(rates)) if rates else np.nan
        share = min(1.0, nominal / maxrate) if maxrate and maxrate > 0 else 1.0
        out[apt] = {"nominal_bts_per_h": nominal, "max_program_rate": maxrate, "bts_share": share}
    return out


def queue_arrays(eps, flights, metar, rate_maps, cap):
    """Per-episode arrays for the queue cost: all arrivals in the window, bins with bad/good state and rates."""
    Q = REPLAY_Q
    fl = flights[(flights["cancelled"] == 0) & flights["sched_arr"].notna() & flights["act_dep"].notna() & flights["sched_dep"].notna()]
    arr = {}
    for e in eps.to_dict("records"):
        if e["ctl"] not in cap or e["eid"] not in rate_maps:
            continue
        s0, end = pd.Timestamp(e["start"]), pd.Timestamp(e["planned_end"])
        f = fl[(fl["dest"] == e["ctl"]) & (fl["sched_arr"] >= s0 - pd.Timedelta(hours=Q["pre_h"])) &
               (fl["sched_arr"] <= end + pd.Timedelta(hours=Q["post_h"]))]
        if f.empty:
            continue
        sarr, sdep, dep = to_min(f["sched_arr"]), to_min(f["sched_dep"]), to_min(f["act_dep"])
        prog = (sarr >= to_min(s0)) & (sarr <= to_min(end))
        g = np.where(prog, np.minimum(f["dep_delay"].fillna(0), f["nas_delay"].fillna(0)).clip(lower=0), 0.0)
        C = to_min(e["C"])
        last = prog & (dep > C - 60) & (dep <= C)
        gbar = float(g[last].mean()) if last.any() else (float(g[prog & (dep <= C)].mean()) if (prog & (dep <= C)).any() else 0.0)
        b0 = to_min(s0.floor("15min")) - 60 * Q["pre_h"]
        b1 = to_min(end) + 60 * (Q["post_h"] + Q["drain_h"])
        edges = np.arange(b0, b1 + Q["bin_min"], Q["bin_min"], dtype=float)
        o = _episode_obs(metar[e["ctl"]], e)[["valid", "good"]].sort_values("valid")
        bins = pd.DataFrame({"valid": pd.to_datetime(edges[:-1] * 60, unit="s", utc=True)})
        good = pd.merge_asof(_ns(bins), _ns(o), on="valid", direction="backward", tolerance=pd.Timedelta("90min"))["good"]
        bad = ~good.astype("boolean").fillna(True).astype(bool).to_numpy()
        bad[edges[:-1] > to_min(end) + 60 * Q["post_h"]] = False   # drain period at nominal capacity
        m = rate_maps[e["eid"]]
        hrs = np.array(sorted(m))
        vals = np.array([m[h] for h in hrs], float)
        idx = np.clip(np.searchsorted(hrs, np.floor(edges[:-1] / 60) * 60, side="right") - 1, 0, len(hrs) - 1)
        rate = vals[idx]
        ax = f["air_excess"].to_numpy(float) if "air_excess" in f else np.full(len(f), np.nan)
        arr[e["eid"]] = {"C": C, "end": to_min(end), "dep": dep, "sdep": sdep, "block": sarr - sdep, "prog": prog,
                         "g": g, "gbar": gbar, "edges": edges, "bad": bad, "rate": rate,
                         "nominal": cap[e["ctl"]]["nominal_bts_per_h"], "share": cap[e["ctl"]]["bts_share"],
                         "air_excess": ax, "_faa": {}}
    return arr


def _ns(df, col="valid"):
    df = df.copy()
    df[col] = pd.to_datetime(df[col], utc=True).astype("datetime64[ns, UTC]")
    return df


def fluid_queue(eta, edges, K):
    """Total airborne waiting minutes of a deterministic fluid queue."""
    d, _ = np.histogram(np.clip(eta, edges[0], edges[-1] - 1e-6), bins=edges)
    q, tot, step = 0.0, 0.0, edges[1] - edges[0]
    for db, kb in zip(d, K):
        q = max(0.0, q + db - kb)
        tot += q * step
    return tot


def _capacity(a, kappa):
    bad_cap = np.minimum(kappa * a["share"] * a["rate"], a["nominal"])
    return np.where(a["bad"], bad_cap, a["nominal"]) * (a["edges"][1] - a["edges"][0]) / 60.0


def policy_departures(a, tau):
    """Counterfactual departures and ground-delay change (positive = ground delay saved) for cancel time tau."""
    C, dep, sdep, g, P = a["C"], a["dep"], a["sdep"], a["g"], a["prog"]
    tau = min(tau, a["end"])
    d = dep.copy()
    if tau < C:
        held = P & (dep > tau)
        red = np.minimum(g, np.clip(dep - np.maximum(tau, sdep), 0, None)) * held
        d = d - red
        return d, float(red.sum()), 0.0
    mid = P & (dep > C) & (dep <= tau)
    d[mid] += a["gbar"]
    return d, 0.0, float(a["gbar"] * mid.sum())


def net_saving_q(a, tau, w, kappa):
    K = _capacity(a, kappa)
    if kappa not in a["_faa"]:
        a["_faa"][kappa] = fluid_queue(a["dep"] + a["block"], a["edges"], K)
    d, save, extra = policy_departures(a, tau)
    ad = fluid_queue(d + a["block"], a["edges"], K)
    return float(save - extra - w * (ad - a["_faa"][kappa])), save, extra, ad - a["_faa"][kappa]


def evaluate_policies_q(eps, epochs, arrays, w, kappa, test_year):
    """Stage 2 tuning/evaluation with the queue cost (same rules, grids and split as stage 2)."""
    ep_by = {k: v.sort_values("t") for k, v in epochs.groupby("eid")}
    ids = [i for i in eps["eid"] if i in ep_by and i in arrays]
    year = eps.set_index("eid")["year"]
    tr = [i for i in ids if year[i] < test_year]
    te = [i for i in ids if year[i] == test_year]
    rules = {f"k{k}": (lambda kk: (lambda d: d["run_good"] >= kk))(k) for k in REPLAY["k_grid"]}
    rules["taf_A"] = lambda d: (d["good_now"] == 1) & (d["taf_bad_2h"] == 0)
    rules["taf_B"] = lambda d: (d["taf_bad_now"] == 0) & (d["taf_bad_2h"] == 0)
    p_tr = epochs.loc[epochs["eid"].isin(tr), "p_bad"].dropna()
    for th in (np.unique(np.quantile(p_tr, np.linspace(0.02, 0.6, 30))) if len(p_tr) else []):
        rules[f"learned_{th:.4f}"] = (lambda tt: (lambda d: d["p_bad"] < tt))(th)
    taus = {name: {i: policy_times(ep_by[i], fn(ep_by[i]), arrays[i]["end"]) for i in ids} for name, fn in rules.items()}
    run = lambda name, idl: np.array([net_saving_q(arrays[i], taus[name][i], w, kappa)[0] for i in idl])
    train_tot = {name: run(name, tr).sum() for name in rules}
    pick = lambda prefix: max([n for n in rules if n.startswith(prefix)], key=lambda n: train_tot[n])
    chosen = {"fixed": pick("k"), "taf": pick("taf_"), "learned": pick("learned_")}
    test = {role: run(name, te) for role, name in chosen.items()}
    test["faa"] = np.zeros(len(te))
    comp = []
    for role, name in chosen.items():
        for i in te:
            net, save, extra, dad = net_saving_q(arrays[i], taus[name][i], w, kappa)
            comp.append({"eid": i, "policy": role, "rule": name, "tau_minus_C_h": (min(taus[name][i], arrays[i]["end"]) - arrays[i]["C"]) / 60,
                         "net_min": net, "save_min": save, "extra_min": extra, "d_airborne_min": dad})
    return {"chosen": chosen, "train_total_h": {k: float(v / 60) for k, v in train_tot.items() if not k.startswith("learned_")} |
            {"learned_best": float(train_tot[chosen["learned"]] / 60)}, "test": test, "test_ids": te,
            "components": pd.DataFrame(comp)}


def queue_validation(arrays):
    """Spearman correlation between modelled FAA-world waiting per arrival and observed extra air time."""
    from scipy.stats import spearmanr
    xs, ys = [], []
    for a in arrays.values():
        n = len(a["dep"])
        ad = fluid_queue(a["dep"] + a["block"], a["edges"], _capacity(a, 1.0))
        ob = np.nanmean(a["air_excess"]) if np.isfinite(a["air_excess"]).any() else np.nan
        if n and np.isfinite(ob):
            xs.append(ad / n)
            ys.append(ob)
    if len(xs) < 10:
        return {"n": len(xs), "spearman": None}
    r = spearmanr(xs, ys)
    return {"n": len(xs), "spearman": float(r.statistic), "p": float(r.pvalue),
            "model_wait_per_arrival_median": float(np.median(xs)), "observed_air_excess_median": float(np.median(ys))}


def replay_verdict_q(eps, epochs, arrays):
    R = REPLAY_Q
    main = evaluate_policies_q(eps, epochs, arrays, R["w"], R["kappa"], REPLAY["test_year"])
    t = main["test"]
    res = {"w_central": R["w"], "kappa_central": R["kappa"], "n_test_episodes": len(main["test_ids"]),
           "chosen": main["chosen"], "train_total_h": main["train_total_h"]}
    for k, v in t.items():
        res[f"test_total_h_{k}"] = float(v.sum() / 60)
        res[f"test_ci_h_{k}"] = [c / 60 for c in boot_ci(v, REPLAY["n_boot"])]
    d_fixed, d_taf = t["learned"] - t["fixed"], t["learned"] - t["taf"]
    res["diff_learned_fixed_h"], res["diff_learned_fixed_ci"] = float(d_fixed.sum() / 60), [c / 60 for c in boot_ci(d_fixed, REPLAY["n_boot"])]
    res["diff_learned_taf_h"], res["diff_learned_taf_ci"] = float(d_taf.sum() / 60), [c / 60 for c in boot_ci(d_taf, REPLAY["n_boot"])]
    res["S1"] = bool(res["test_ci_h_learned"][0] > 0)
    res["S2"] = bool(res["diff_learned_fixed_ci"][0] > 0)
    res["S3"] = bool(res["diff_learned_taf_ci"][0] > 0)
    grid = []
    for w in R["w_grid"]:
        for kappa in R["kappa_grid"]:
            if w == R["w"] and kappa == R["kappa"]:
                r = t["learned"]
            else:
                r = evaluate_policies_q(eps, epochs, arrays, w, kappa, REPLAY["test_year"])["test"]["learned"]
            ci = boot_ci(r, REPLAY["n_boot"])
            grid.append({"w": w, "kappa": kappa, "total_h": float(r.sum() / 60), "ci_h": [c / 60 for c in ci], "pass": bool(ci[0] > 0)})
    res["robustness"] = grid
    res["S4"] = bool(all(g["pass"] for g in grid))
    if not (res["S1"] and res["S4"]):
        res["verdict"] = "NO_GO"
    elif res["S2"] and res["S3"]:
        res["verdict"] = "GO_METHOD"
    else:
        res["verdict"] = "GO_EMPIRICAL"
    return clean_json(res), main["components"]

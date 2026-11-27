"""Build notebook 27 (GDP paper: ground stops after cancellation, trade-off curve)."""
from pathlib import Path
import base64, hashlib, json, textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "04_ground_stops_and_tradeoff.ipynb"


def cell(kind, src):
    t = textwrap.dedent(src).strip() + "\n"
    return nbf.v4.new_markdown_cell(t) if kind == "md" else nbf.v4.new_code_cell(t)


def main():
    mods = {n: (ROOT / "src" / n).read_bytes() for n in ("gdp.py", "paper.py")}
    emb = {n: (base64.b64encode(b).decode(), hashlib.sha256(b).hexdigest()) for n, b in mods.items()}
    cells = [
        cell("md", """
        # 27 · GDP: paradas en tierra después de la cancelación y curva del dilema

        Especificado el 25/11/2026 antes de correrlo (`docs/analysis_log.md`):

        1. **¿Hay una nueva intervención tras cancelar?** GDP nuevo o parada en tierra en el mismo aeropuerto dentro de 2 y 6 h, frente al fondo de días sin GDP y según si el METAR muestra que el mal tiempo volvió.
        2. **Curva del dilema:** cuánto retraso atribuible se acumula al esperar w minutos después de la recuperación R, frente al riesgo de recaída a 2 h si se termina en R + w.

        Usa la caché de los notebooks 21 a 26. Solo descarga las páginas de los avisos de paradas en tierra que no estén guardadas (unos minutos). Usa **CPU** y **autoriza Drive** cuando lo pida.
        """),
        cell("code", '''
        PROJECT_FOLDER = "air-transport-topology" # @param {type:"string"}
        RESULTS_MODE = "full" # @param ["full", "smoke"]
        WORKERS = 4
        '''),
        cell("code", f'''
        import base64, hashlib, sys, json, time
        from pathlib import Path
        from google.colab import drive
        drive.mount("/content/drive")
        ROOT = Path("/content/drive/MyDrive") / PROJECT_FOLDER / "gdp_stopping"
        RES = ROOT / "results" / RESULTS_MODE
        OUTP = RES / "paper27"; OUTP.mkdir(parents=True, exist_ok=True)
        assert (RES / "episodes.csv").exists(), f"No encuentro {{RES / 'episodes.csv'}}: ¿montaste el Drive correcto?"
        EMB = {json.dumps({n: list(v) for n, v in emb.items()})}
        moddir = Path("/content/gdp_code"); moddir.mkdir(exist_ok=True)
        for name, (payload, sha) in EMB.items():
            raw = base64.b64decode(payload)
            assert hashlib.sha256(raw).hexdigest() == sha, f"copia alterada de {{name}}"
            (moddir / name).write_bytes(raw)
        sys.path.insert(0, str(moddir))
        import importlib, gdp, paper
        importlib.reload(gdp); importlib.reload(paper)
        import numpy as np, pandas as pd
        print("gdp", EMB["gdp.py"][1][:12], "| paper", EMB["paper.py"][1][:12], "| resultados en", OUTP)
        '''),
        cell("md", "## 1. Episodios, METAR y vuelos (caché)"),
        cell("code", '''
        t0 = time.time()
        ep = pd.read_csv(RES / "episodes.csv")
        for c in ["issue_utc", "start", "initial_end", "current_end", "actual_end", "planned_end_at_end", "cnx_period_end"]:
            if c in ep:
                ep[c] = pd.to_datetime(ep[c], utc=True)
        AIRPORTS = [a for a in sorted(ep["ctl"].dropna().unique()) if a in gdp.RING]
        years = sorted(ep["start"].dropna().dt.year.unique().tolist())
        metar = {a: gdp.add_ring(gdp.fetch_metar(ROOT, a, years), gdp.fetch_ring(ROOT, a, years)) for a in AIRPORTS}
        epw, _ = gdp.episode_weather(ep, metar)
        flights = pd.read_parquet(RES / "flights_inbound.parquet")
        for c in ["sched_arr", "act_arr", "sched_dep", "act_dep"]:
            flights[c] = pd.to_datetime(flights[c], utc=True)
        print("episodios:", len(ep), "| vuelos:", len(flights), f"| {time.time()-t0:.0f} s")
        '''),
        cell("md", "## 2. Avisos de paradas en tierra (listas diarias ya guardadas)"),
        cell("code", '''
        t0 = time.time()
        days = [d.date() for d in pd.date_range(f"{min(years)}-01-01", f"{max(years)}-12-31", freq="D")]
        lists = gdp.fetch_lists(ROOT, days, workers=WORKERS)
        lists["airport"] = lists["fac"].fillna("").str.split("/").str[0]
        sel = lists[lists["title"].map(paper.is_gs_title) & lists["airport"].isin(AIRPORTS)].copy()
        print("avisos listados:", len(lists), "| paradas en tierra en aeropuertos objetivo:", len(sel), f"| {time.time()-t0:.0f} s")
        print(sel["title"].value_counts().head(10).to_string())
        if sel.empty:
            st = lists[lists["title"].str.upper().str.contains("STOP", na=False)]
            print("títulos con STOP:", st["title"].value_counts().head(10).to_string())
        '''),
        cell("code", '''
        t0 = time.time()
        if len(sel):
            sel = gdp.fetch_advisories(ROOT, sel, workers=WORKERS)
            from datetime import date
            gs = pd.DataFrame([dict(paper.parse_gs(Path(r["path"]).read_text(errors="replace"), r["title"], r["fac"],
                                                   html_text=gdp.html_text), day=r["day"], advn=r["advn"])
                               for r in sel.to_dict("records")])
        else:
            gs = pd.DataFrame(columns=["ctl", "sig_utc", "gs_cnx", "condition", "title"])
        gs["sig_utc"] = pd.to_datetime(gs["sig_utc"], utc=True)
        gs.to_csv(OUTP / "ground_stops_parsed.csv", index=False)
        print("paradas parseadas:", len(gs), "| sin hora:", int(gs["sig_utc"].isna().sum()), "| cancelaciones:", int(gs["gs_cnx"].sum()),
              f"| {time.time()-t0:.0f} s")
        print(gs[~gs["gs_cnx"]].groupby("ctl").size().to_string())
        print(gs["condition"].fillna("").str.upper().str.slice(0, 30).value_counts().head(8).to_string())
        '''),
        cell("md", "## 3. Nueva intervención después de cancelar un GDP por clima"),
        cell("code", '''
        d = paper.reintervention(epw, gs, metar)
        d.to_csv(OUTP / "reintervention_episodes.csv", index=False)
        bg = paper.gs_background(gs, epw, gdp.TZ)
        rein = paper.reintervention_summary(d, bg)
        a6, b6 = rein["6h"]["any"], rein["background_gs_6h_mean"]
        r1, r0 = rein["any_6h_given_metar_relapse"]["rate"], rein["any_6h_given_no_metar_relapse"]["rate"]
        rein["reading"] = ("relapses handled by ground stops" if (b6 is not None and a6 >= 2 * b6 and r1 is not None and r0 is not None and r1 > r0)
                           else "METAR relapse overstates operational relapse")
        print(json.dumps(gdp.clean_json(rein), indent=1))
        print("\\nLECTURA:", rein["reading"])
        '''),
        cell("md", "## 4. Curva del dilema"),
        cell("code", '''
        t0 = time.time()
        pool = paper.baseline_pool(flights, ep, metar, gdp.TZ)
        fine, coarse = paper.baseline_table(pool, gdp.TZ)
        curve, lag = paper.tradeoff_curve(epw, flights, fine, coarse, gdp.TZ, metar)
        curve.to_csv(OUTP / "tradeoff_curve.csv", index=False)
        paper.figure_tradeoff(curve, lag, OUTP / "fig_tradeoff.png")
        print(curve.round(3).to_string(index=False))
        print(lag, f"| {time.time()-t0:.0f} s")
        from IPython.display import Image, display
        display(Image(str(OUTP / "fig_tradeoff.png")))
        '''),
        cell("code", '''
        out = gdp.clean_json({"reintervention": rein, "tradeoff_lag": lag, "tradeoff_curve": curve.to_dict("records"),
                              "n_ground_stops": int((~gs["gs_cnx"]).sum()) if len(gs) else 0,
                              "code": {n: v[1] for n, v in EMB.items()}})
        (OUTP / "paper27.json").write_text(json.dumps(out, indent=1))
        import shutil
        shutil.make_archive("/content/gdp_paper27_results", "zip", OUTP)
        print("Listo. Devuelve /content/gdp_paper27_results.zip")
        '''),
        cell("md", "**Qué devolver:** `gdp_paper27_results.zip` (panel de archivos de Colab, en /content)."),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                    "colab": {"provenance": []}})
    OUT.write_text(nbf.writes(nb))
    print(OUT, {n: v[1][:12] for n, v in emb.items()})


if __name__ == "__main__":
    main()

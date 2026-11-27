"""Build notebook 26 (GDP empirical paper analyses). Embeds gdp.py and paper.py (base64 + SHA-256)."""
from pathlib import Path
import base64, hashlib, json, textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03_attributable_delay_relapse_survival_taf.ipynb"


def cell(kind, src):
    t = textwrap.dedent(src).strip() + "\n"
    return nbf.v4.new_markdown_cell(t) if kind == "md" else nbf.v4.new_code_cell(t)


def main():
    mods = {n: (ROOT / "src" / n).read_bytes() for n in ("gdp.py", "paper.py")}
    emb = {n: (base64.b64encode(b).decode(), hashlib.sha256(b).hexdigest()) for n, b in mods.items()}
    cells = [
        cell("md", """
        # 26 · GDP: análisis para el paper empírico

        Cuatro análisis especificados el 24/11/2026 antes de correrlos (`docs/analysis_log.md`):

        1. **Placebo:** retraso posterior a la recuperación R descontando la línea base de días sin GDP. Regla: se mantiene la afirmación si la proporción atribuible es ≥ 10 % con IC > 0.
        2. **Supervivencia de la recaída** (Kaplan-Meier) por aeropuerto y por tipo de GDP.
        3. **Fiabilidad del TAF** (diagrama, Brier y skill score) para los modelos de Q4′.
        4. **Conjunto público de episodios** con su diccionario de datos.

        Reutiliza la caché de los notebooks 21 a 24 en Drive (`episodes.csv`, METAR, `flights_inbound.parquet` y `relapse_events_taf.csv`). Usa **CPU**; toma unos 10 a 20 minutos. **Autoriza el acceso a Drive** cuando lo pida: sin Drive no encuentra la caché.
        """),
        cell("code", '''
        PROJECT_FOLDER = "air-transport-topology" # @param {type:"string"}
        RESULTS_MODE = "full" # @param ["full", "smoke"]
        '''),
        cell("code", f'''
        import base64, hashlib, sys, json, time
        from pathlib import Path
        from google.colab import drive
        drive.mount("/content/drive")
        ROOT = Path("/content/drive/MyDrive") / PROJECT_FOLDER / "gdp_stopping"
        RES = ROOT / "results" / RESULTS_MODE
        OUTP = RES / "paper"; OUTP.mkdir(parents=True, exist_ok=True)
        for f in ["episodes.csv", "relapse_events_taf.csv"]:
            assert (RES / f).exists(), f"No encuentro {{RES / f}}: ¿montaste el Drive correcto y corriste los notebooks 21 y 22?"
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
        fcache = RES / "flights_inbound.parquet"
        if fcache.exists():
            flights = pd.read_parquet(fcache)
        else:
            months = pd.period_range(f"{min(years)}-01", f"{max(years)}-12", freq="M")
            flights = gdp.add_air_excess(pd.concat([gdp.read_bts(gdp.fetch_bts_month(ROOT, p.year, p.month), AIRPORTS)
                                                    for p in months], ignore_index=True))
            flights.to_parquet(fcache, index=False)
        for c in ["sched_arr", "act_arr", "sched_dep", "act_dep"]:
            flights[c] = pd.to_datetime(flights[c], utc=True)
        print("episodios:", len(ep), "| por clima:", int(epw["weather"].sum()), "| vuelos:", len(flights), f"| {time.time()-t0:.0f} s")
        '''),
        cell("md", "## 2. Placebo: retraso atribuible al GDP y retraso después de R"),
        cell("code", '''
        t0 = time.time()
        base_obs = {a: m.assign(good=m["good"]) for a, m in metar.items()}
        pool = paper.baseline_pool(flights, ep, base_obs, gdp.TZ)
        fine, coarse = paper.baseline_table(pool, gdp.TZ)
        att = paper.attributable_stakes(epw, flights, fine, coarse, gdp.TZ)
        att.to_csv(OUTP / "placebo_episodes.csv", index=False)
        plac = paper.placebo_summary(att)
        plac["baseline_pool_flights"] = int(len(pool))
        plac["baseline_by_airport_min"] = pool.assign(g=pool["dep_delay"].clip(lower=0)).groupby("dest")["g"].mean().round(2).to_dict()
        print(json.dumps(gdp.clean_json(plac), indent=1))
        print("\\nRETRASO DESPUÉS DE R:", "SE MANTIENE" if plac["post_R_claim_retained"] else "SE REFORMULA COMO COTA",
              f"| {time.time()-t0:.0f} s")
        '''),
        cell("md", "## 3. Supervivencia de la recaída"),
        cell("code", '''
        dR = paper.relapse_durations(epw, metar, origin="R")
        dT = paper.relapse_durations(epw, metar, origin="tau1")
        surv = {"origin_R60": {"by_airport": paper.survival_summary(dR, "ctl"), "by_type": paper.survival_summary(dR, "wx_type")},
                "origin_first_good": {"by_airport": paper.survival_summary(dT, "ctl"), "by_type": paper.survival_summary(dT, "wx_type")}}
        dR.to_csv(OUTP / "relapse_durations_R60.csv", index=False)
        dT.to_csv(OUTP / "relapse_durations_first_good.csv", index=False)
        paper.figure_survival(dR, dT, OUTP / "fig_relapse_survival.png")
        s = surv["origin_R60"]["by_airport"]
        print("desde R + 60 min: n", s["n"], "| F(2 h)", {k: round(v, 3) for k, v in s["F_120"].items()},
              "| F(6 h)", {k: round(v, 3) for k, v in s["F_360"].items()})
        print("log-rank aeropuertos:", s["logrank"], "| tipos:", surv["origin_R60"]["by_type"]["logrank"])
        for k, g in surv["origin_R60"]["by_type"]["groups"].items():
            print(f"  {k:13s} n={g['n']:4d}  F(1h)={g['F_60']['F']:.3f}  F(2h)={g['F_120']['F']:.3f}  F(6h)={g['F_360']['F']:.3f}")
        from IPython.display import Image, display
        display(Image(str(OUTP / "fig_relapse_survival.png")))
        '''),
        cell("md", "## 4. Fiabilidad del TAF (modelos de Q4′, prueba 2025)"),
        cell("code", '''
        ev = pd.read_csv(RES / "relapse_events_taf.csv")
        preds = paper.relapse_predictions(ev, gdp.TAF_FEATURES + ["taf_missing"])
        preds.to_csv(OUTP / "taf_test_predictions.csv", index=False)
        rel = paper.taf_reliability_summary(preds)
        rel["relapse_by_taf_bad_2h"] = ev.groupby("taf_bad_2h")["relapse"].agg(["size", "mean"]).round(3).reset_index().to_dict("records")
        paper.figure_reliability(preds, OUTP / "fig_taf_reliability.png")
        print(json.dumps(gdp.clean_json(rel), indent=1))
        display(Image(str(OUTP / "fig_taf_reliability.png")))
        '''),
        cell("md", "## 5. Conjunto público de episodios y resumen"),
        cell("code", '''
        pub = paper.public_dataset(epw, att)
        pub.to_csv(OUTP / "gdp_episodes_2023_2025.csv", index=False)
        (OUTP / "gdp_episodes_DATA_DICTIONARY.md").write_text(paper.data_dictionary_md())
        out = gdp.clean_json({"placebo": plac, "survival": surv, "taf_reliability": rel,
                              "dataset_rows": int(len(pub)), "code": {n: v[1] for n, v in EMB.items()}})
        (OUTP / "paper_analyses.json").write_text(json.dumps(out, indent=1))
        print("filas del conjunto público:", len(pub))
        import shutil
        shutil.make_archive("/content/gdp_paper_results", "zip", OUTP)
        print("Listo. Devuelve /content/gdp_paper_results.zip (o la carpeta", OUTP, ")")
        '''),
        cell("md", "**Qué devolver:** `gdp_paper_results.zip` (panel de archivos de Colab, en /content) o la carpeta `results/full/paper/` de Drive."),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                    "colab": {"provenance": []}})
    OUT.write_text(nbf.writes(nb))
    print(OUT, {n: v[1][:12] for n, v in emb.items()})


if __name__ == "__main__":
    main()

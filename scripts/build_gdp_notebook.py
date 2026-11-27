"""Build notebook 21 (GDP early cancellation as optimal stopping: feasibility).

The notebook embeds src/gdp.py verbatim (base64 + SHA-256), so it runs in Colab
without GitHub access. Regenerate after editing the module:
    python scripts/build_gdp_notebook.py
"""
from pathlib import Path
import base64
import hashlib
import textwrap

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_reconstruct_episodes_weather_flights.ipynb"
OUT22 = ROOT / "notebooks" / "02_taf_relapse_models.ipynb"
OUT23 = ROOT / "notebooks" / "supplementary" / "S1_exposure_counterfactual.ipynb"
OUT24 = ROOT / "notebooks" / "supplementary" / "S2_queue_counterfactual.ipynb"


def cell(kind, source):
    text = textwrap.dedent(source).strip() + "\n"
    return nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text)


def main():
    raw = (ROOT / "src" / "gdp.py").read_bytes()
    payload, digest = base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()
    cells = [
        cell("md", """
        # 21 · Cancelación anticipada de GDP como parada óptima: prueba de viabilidad

        Reconstruye los Ground Delay Programs (GDP) desde la base pública de avisos del ATCSCC,
        los cruza con METAR (Iowa Environmental Mesonet) y con vuelos BTS, y evalúa cuatro
        preguntas con umbrales fijados **antes** de ver los datos:

        | | Pregunta | Criterio GO |
        |---|---|---|
        | Q1 | ¿Se reconstruye el ciclo de vida de los GDP? | ≥ 3 aeropuertos con ≥ 100 GDP por clima (2023–2025) |
        | Q2 | ¿Hay algo en juego? | ≥ 30 % de GDP por clima cancelados ≥ 1 h antes, mediana de holgura ≥ 1 h, y ≥ 10 % del retraso en tierra tomado después de la recuperación meteorológica |
        | Q3 | ¿La recuperación es estocástica? | Recaída en ≤ 2 h tras la primera recuperación sostenida en ≥ 10 % de los casos, y difusión D2 > 0 en todos los niveles de z bajo saturación |
        | Q4 | ¿Una regla dependiente del estado supera a una regla fija? | AUC fuera de tiempo (prueba 2025) ≥ 0,65 para predecir la recaída, y mediana del retraso de la cancelación tras R ≥ 45 min |

        Veredictos posibles: `GO`, `NO_GO_DATA`, `NO_GO_STAKES`, `NO_GO_DETERMINISTIC`,
        `REFORMULATE_FIXED_RULE_SUFFICES`.

        **Primera ejecución:** deja `RUN_MODE = "smoke"` (julio de 2024, 5 aeropuertos, unos 10 minutos).
        Revisa que la sección 3 encuentre avisos y luego cambia a `"full"` (2023–2025, 8 aeropuertos;
        de 1 a 2 horas la primera vez, todo queda en caché en Drive y se puede reanudar).
        Usa **CPU**.
        """),
        cell("md", "## 1. Configuración"),
        cell("code", '''
        RUN_MODE = "smoke" # @param ["smoke", "full"]
        PROJECT_FOLDER = "air-transport-topology" # @param {type:"string"}
        USE_GOOGLE_DRIVE = True # @param {type:"boolean"}
        WORKERS = 4 # @param {type:"integer"}

        if RUN_MODE == "smoke":
            START, END = "2024-07-01", "2024-07-31"
            AIRPORTS = ["EWR", "LGA", "SFO", "ORD", "DTW"]
        else:
            START, END = "2023-01-01", "2025-12-31"
            AIRPORTS = ["EWR", "LGA", "JFK", "SFO", "BOS", "ORD", "ATL", "PHL"]
        print(RUN_MODE, START, END, AIRPORTS)
        '''),
        cell("md", "## 2. Carpeta de trabajo y código"),
        cell("code", f'''
        import base64, hashlib, sys, os, json
        from pathlib import Path
        if USE_GOOGLE_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            ROOT = Path("/content/drive/MyDrive") / PROJECT_FOLDER / "gdp_stopping"
        else:
            ROOT = Path("/content") / PROJECT_FOLDER / "gdp_stopping"
        ROOT.mkdir(parents=True, exist_ok=True)
        OUT = ROOT / "results" / RUN_MODE
        OUT.mkdir(parents=True, exist_ok=True)

        PAYLOAD = "{payload}"
        SHA256 = "{digest}"
        raw = base64.b64decode(PAYLOAD)
        assert hashlib.sha256(raw).hexdigest() == SHA256, "copia del código alterada"
        moddir = Path("/content/gdp_code"); moddir.mkdir(exist_ok=True)
        (moddir / "gdp.py").write_bytes(raw)
        sys.path.insert(0, str(moddir))
        import importlib, gdp; importlib.reload(gdp)
        import numpy as np, pandas as pd
        print("código", SHA256[:12], "| datos en", ROOT)
        '''),
        cell("md", """
        ## 3. Avisos del ATCSCC: listas diarias y avisos de GDP

        Si una lista diaria no trae enlaces, el código recorre los números de aviso de ese día
        (más lento). Si **ningún** día trae avisos de GDP, se detiene y muestra el HTML para diagnosticar.
        """),
        cell("code", '''
        from datetime import date
        days = [d.date() for d in pd.date_range(START, END, freq="D")]
        lists = gdp.fetch_lists(ROOT, days, workers=WORKERS)
        lists["airport"] = lists["fac"].fillna("").str.split("/").str[0]
        scanned = lists["scanned"].fillna(False).astype(bool) if "scanned" in lists else pd.Series(False, index=lists.index)
        print("días:", len(days), "| avisos listados:", len(lists),
              "| días recorridos por número:", lists.loc[scanned, "day"].nunique())
        sel = lists[lists["title"].map(gdp.is_gdp_title) & lists["airport"].isin(AIRPORTS)].copy()
        print("avisos GDP en aeropuertos objetivo:", len(sel))
        print(sel.groupby("airport").size().to_string())
        print(sel["title"].value_counts().head(12).to_string())
        if sel.empty:
            sample = sorted((ROOT / "raw" / "faa_adv" / "lists").glob("*.html"))[0]
            print(sample, "\\n", sample.read_text(errors="replace")[:3000])
            raise RuntimeError("Sin avisos de GDP: revisar el formato de la lista (salida de arriba).")
        '''),
        cell("code", '''
        sel = gdp.fetch_advisories(ROOT, sel, workers=WORKERS)
        adv = gdp.parse_all(sel)
        print(adv["kind"].value_counts().to_string())
        bad = adv[(adv["kind"] != "cnx") & adv["period_end"].isna() & (adv["kind"] != "proposed")]
        print("avisos de programa sin periodo legible:", len(bad))
        if len(bad):
            print(bad[["day", "advn", "ctl", "title"]].head(10).to_string())
        adv.to_csv(OUT / "advisories_parsed.csv", index=False)
        '''),
        cell("md", "## 4. Episodios GDP (Q1, y primera parte de Q2)"),
        cell("code", '''
        ep = gdp.build_episodes(adv)
        ep.to_csv(OUT / "episodes.csv", index=False)
        print(ep["outcome"].value_counts().to_string())
        wx = ep[ep["weather"] & ep["outcome"].isin(["cnx", "expired"])]
        tab = wx.groupby("ctl").agg(gdp_clima=("start", "size"), cancelados_antes=("early", "mean"),
                                    holgura_mediana_h=("slack_h", lambda s: s[s >= gdp.EARLY_SLACK_H].median()),
                                    duracion_mediana_h=("duration_h", "median"))
        print(tab.round(2).to_string())
        print(wx["wx_type"].value_counts().to_string())
        print(ep.loc[ep["outcome"] == "cnx", "cnx_comment"].str.upper().value_counts().head(10).to_string())
        '''),
        cell("md", """
        ## 4b. Control de la holgura

        La holgura es el fin programado del **último aviso de programa** menos la hora de cancelación.
        El fin de la línea `GDP CNX PERIOD` no es el fin programado (en el smoke difería en el 98 % de
        los casos), así que se guarda aparte como `cnx_period_end` y no se usa.
        """),
        cell("code", '''
        c = ep[ep["outcome"] == "cnx"].copy()
        print("holgura (h) por tipo:")
        print(c.groupby("wx_type")["slack_h"].describe().round(2).to_string())
        print("holgura negativa (cancelación después del fin programado):", int((c["slack_h"] < -0.1).sum()))
        cols = ["ctl", "start", "current_end", "actual_end", "slack_h", "n_ext", "condition"]
        print(c[cols].sample(min(12, len(c)), random_state=1).sort_values("start").to_string())
        '''),
        cell("md", """
        ## 5. METAR y recuperación meteorológica R (Q3, Q4)

        Para GDP por tormenta, la recuperación exige que no haya convección (TS, VCTS, nubes CB/TCU)
        ni en el aeropuerto ni en un anillo de estaciones cercanas (unos 50 nm) durante 60 min.
        Para techo, visibilidad o viento se usa el METAR del aeropuerto.
        """),
        cell("code", '''
        years = list(range(int(START[:4]), int(END[:4]) + 1))
        metar = {}
        for a in AIRPORTS:
            obs = gdp.fetch_metar(ROOT, a, years)
            ring = gdp.fetch_ring(ROOT, a, years)
            metar[a] = gdp.add_ring(obs, ring)
            print(a, len(obs), "observaciones | estaciones del anillo:", gdp.RING.get(a, []),
                  "| horas con convección cerca:", round(float(metar[a]["ring_conv"].fillna(0).gt(0).mean()), 3))
        epw, events = gdp.episode_weather(ep, metar)
        epw.to_csv(OUT / "episodes_weather.csv", index=False)
        events.to_csv(OUT / "relapse_events.csv", index=False)
        w = epw[epw["weather"]]
        print("mal tiempo al inicio, por tipo:")
        print(w.groupby("wx_type")["bad_at_start"].apply(lambda x: x.astype("boolean").fillna(False).mean()).round(3).to_string())
        wb = w[w["bad_at_start"].astype("boolean").fillna(False).astype(bool)]
        print("episodios interpretables:", len(wb), "| con R:", round(wb["R"].notna().mean(), 3),
              "| recaída tras R:", round(wb["relapse_R"].mean(), 3))
        '''),
        cell("md", "## 6. Vuelos BTS: retraso en tierra antes y después de R (Q2)"),
        cell("code", '''
        months = pd.period_range(START[:7], END[:7], freq="M")
        frames = []
        for p in months:
            path = gdp.fetch_bts_month(ROOT, p.year, p.month)
            frames.append(gdp.read_bts(path, AIRPORTS))
            print(p, len(frames[-1]))
        flights = gdp.add_air_excess(pd.concat(frames, ignore_index=True))
        stakes = gdp.delay_stakes(epw, flights)
        stakes.to_csv(OUT / "stakes.csv", index=False)
        print(stakes[["ground_delay_min", "unnecessary_min"]].sum().div(60).round(0).to_string())
        '''),
        cell("md", """
        ## 7. Kramers-Moyal, predicción de recaídas y veredicto

        Se evalúan dos estratos con los mismos umbrales. **Primario** (registrado el 19/11/2026): todos
        los GDP por clima. **Secundario** (declarado el 20/11/2026, tras el smoke y antes de la corrida
        completa): solo techo y visibilidad, porque el METAR, aun con el anillo, no detecta cerca de la
        mitad de las restricciones convectivas y ahí R no está bien medida.
        """),
        cell("code", '''
        summary = {"run_mode": RUN_MODE, "start": START, "end": END, "airports": AIRPORTS, "code_sha256": SHA256}
        for name, types in [("primary_all_weather", None), ("secondary_ceiling_vis", ["ceiling_vis"])]:
            s_, km_ = gdp.run_stratum(types, ep, epw, stakes, events, metar)
            km_.to_csv(OUT / f"km_{name}.csv", index=False)
            summary[name] = s_
            print(f"\\n===== {name} =====")
            print(km_.round(3).to_string())
            print(json.dumps({k: v for k, v in s_.items() if k != "criteria"}, indent=1))
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        _, km = gdp.km_coefficients(metar, epw[epw["wx_type"] == "ceiling_vis"])
        fig = gdp.make_figures(ep, epw, km, OUT)
        print("\\nVEREDICTO primario:", summary["primary_all_weather"]["verdict"],
              "| secundario (techo/visibilidad):", summary["secondary_ceiling_vis"]["verdict"], "| resultados en", OUT)
        '''),
        cell("code", '''
        from IPython.display import Image, display
        display(Image(str(fig)))
        '''),
        cell("md", """
        ## 8. Qué enviar de vuelta

        Desde la carpeta `results/<modo>/` en Drive: `summary.json`, `episodes_weather.csv`,
        `stakes.csv`, `km_*.csv`, `relapse_events.csv` y `gdp_feasibility.png`.
        Con eso se escribe el informe GO/NO_GO sin volver a descargar nada.
        """),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                     "colab": {"provenance": []}})
    OUT.write_text(nbf.writes(nb))
    print(OUT, digest[:12])
    build22(payload, digest)
    build23(payload, digest)
    build24(payload, digest)


def build22(payload, digest):
    cells = [
        cell("md", """
        # 22 · Q4′: ¿los pronósticos TAF permiten predecir la recaída?

        La corrida completa del notebook 21 dio `REFORMULATE`: Q1–Q3 pasan, pero con solo METAR la
        recaída tras la primera observación buena se predice con AUC 0,63 (umbral 0,65). La mitad
        de las cancelaciones del FAA ocurre antes de que el METAR muestre la recuperación, así que el
        FAA decide con pronósticos.

        **Criterio fijado el 20/11/2026, antes de descargar ningún TAF:** Q4′ pasa si el mejor AUC
        fuera de tiempo (entrena 2023–2024, prueba 2025) con METAR + TAF es ≥ 0,65, con los mismos
        eventos, modelos y partición que Q4. Si no pasa, se cierra el paper de parada óptima.

        Rasgos TAF (del último TAF emitido **antes** del momento de decisión, nunca después): mal tiempo
        previsto ahora, en las 2 h siguientes y en grupos TEMPO/PROB, z mínimo previsto, horas hasta
        el primer grupo bueno, antigüedad del TAF y si es enmienda (AMD).

        Reutiliza la caché de Drive de la corrida completa: solo descarga los TAF (unos minutos). Usa **CPU**.
        """),
        cell("code", '''
        PROJECT_FOLDER = "air-transport-topology" # @param {type:"string"}
        USE_GOOGLE_DRIVE = True # @param {type:"boolean"}
        RESULTS_MODE = "full" # @param ["full", "smoke"]
        '''),
        cell("code", f'''
        import base64, hashlib, sys, json
        from pathlib import Path
        if USE_GOOGLE_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            ROOT = Path("/content/drive/MyDrive") / PROJECT_FOLDER / "gdp_stopping"
        else:
            ROOT = Path("/content") / PROJECT_FOLDER / "gdp_stopping"
        RES = ROOT / "results" / RESULTS_MODE
        assert (RES / "episodes.csv").exists(), f"No encuentro {{RES / 'episodes.csv'}}: corre antes el notebook 21"
        PAYLOAD = "{payload}"
        SHA256 = "{digest}"
        raw = base64.b64decode(PAYLOAD)
        assert hashlib.sha256(raw).hexdigest() == SHA256, "copia del código alterada"
        moddir = Path("/content/gdp_code"); moddir.mkdir(exist_ok=True)
        (moddir / "gdp.py").write_bytes(raw)
        sys.path.insert(0, str(moddir))
        import importlib, gdp; importlib.reload(gdp)
        import numpy as np, pandas as pd
        print("código", SHA256[:12], "| resultados en", RES)
        '''),
        cell("md", "## 1. Episodios y eventos de recaída (desde la caché)"),
        cell("code", '''
        ep = pd.read_csv(RES / "episodes.csv")
        for c in ["issue_utc", "start", "initial_end", "current_end", "actual_end", "planned_end_at_end", "cnx_period_end"]:
            if c in ep:
                ep[c] = pd.to_datetime(ep[c], utc=True)
        AIRPORTS = sorted(ep["ctl"].dropna().unique().tolist())
        years = sorted(ep["start"].dropna().dt.year.unique().tolist())
        metar = {}
        for a in AIRPORTS:
            if a not in gdp.RING:
                continue
            metar[a] = gdp.add_ring(gdp.fetch_metar(ROOT, a, years), gdp.fetch_ring(ROOT, a, years))
        epw, events = gdp.episode_weather(ep, metar)
        print("eventos de recaída:", len(events), "(la corrida completa tuvo 769) | tasa:", round(events["relapse"].mean(), 3))
        print(events.groupby("year")["relapse"].agg(["size", "mean"]).round(3).to_string())
        '''),
        cell("md", "## 2. TAF (Iowa Environmental Mesonet)"),
        cell("code", '''
        taf = {}
        for a in metar:
            taf[a] = gdp.fetch_taf(ROOT, a, sorted(set(years) | {min(years) - 1}))
            print(a, len(taf[a]), "grupos |", taf[a]["valid"].nunique(), "emisiones | AMD:",
                  round(taf[a].groupby("valid")["amd_issue"].first().mean(), 3))
        print(taf[list(taf)[0]][["valid", "fx_valid", "end", "kind", "vis", "ceil", "ts", "bad", "raw"]].head(8).to_string())
        ev = gdp.add_taf(events, taf)
        print("eventos con TAF:", round(1 - ev["taf_missing"].mean(), 3))
        print(ev[gdp.TAF_FEATURES].describe().round(2).to_string())
        print("recaída según el TAF previsto en las 2 h siguientes:")
        print(ev.groupby("taf_bad_2h")["relapse"].agg(["size", "mean"]).round(3).to_string())
        ev.to_csv(RES / "relapse_events_taf.csv", index=False)
        '''),
        cell("md", "## 3. Q4′ y veredicto"),
        cell("code", '''
        out = {"code_sha256": SHA256}
        out["primary_all_weather"] = gdp.q4_prime(ev)
        out["secondary_ceiling_vis"] = gdp.q4_prime(ev[ev["wx_type"] == "ceiling_vis"].reset_index(drop=True))
        (RES / "q4_prime.json").write_text(json.dumps(out, indent=1))
        for k in ["primary_all_weather", "secondary_ceiling_vis"]:
            r = out[k]
            print(f"\\n===== {k} | eventos {r['n_events']} | cobertura TAF {r['taf_coverage']} =====")
            for m in ["metar_only", "metar_taf", "taf_only"]:
                x = r[m]
                print(f"{m:11s} logit {x.get('auc_logit')}  {x.get('auc_logit_ci')} | gbm {x.get('auc_gbm')}  {x.get('auc_gbm_ci')}")
            print("VEREDICTO:", r["verdict"], "| mejor AUC METAR+TAF:", r["best_auc_metar_taf"])
        '''),
        cell("md", "Devuelve `q4_prime.json` (y, si quieres, `relapse_events_taf.csv`) desde `results/full/`."),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                     "colab": {"provenance": []}})
    OUT22.write_text(nbf.writes(nb))
    print(OUT22, digest[:12])



def build23(payload, digest):
    cells = [
        cell("md", """
        # 23 · Etapa 2: simulación de políticas de cancelación sobre los GDP históricos

        ¿Una política que use METAR + TAF cancela mejor que el FAA, y deja espacio para un método más
        rico que una regla simple con TAF? Los criterios S1–S4 y el modelo de costos se fijaron el
        20/11/2026 **antes** de escribir este código (README de `gdp_stopping/`, sección "Etapa 2").

        | | Criterio (prueba 2025, IC 95 % por bootstrap de episodios) |
        |---|---|
        | S1 | La política aprendida ahorra frente al FAA |
        | S2 | La política aprendida supera a la mejor regla fija de k observaciones |
        | S3 | La política aprendida supera a la mejor regla simple con TAF |
        | S4 | S1 se mantiene con H ∈ {calibrado, 15, 30} min y w ∈ {1,5; 2; 3} |

        `GO_METHOD` si S1–S4; `GO_EMPIRICAL` si S1, S2 y S4 sin S3; `NO_GO` si falla S1 o S4.

        Reutiliza toda la caché de Drive (episodios, METAR, TAF y BTS de la corrida completa). Usa **CPU**;
        tarda unos 20–30 minutos, casi todo en leer BTS y construir las épocas de decisión.
        """),
        cell("code", '''
        PROJECT_FOLDER = "air-transport-topology" # @param {type:"string"}
        USE_GOOGLE_DRIVE = True # @param {type:"boolean"}
        RESULTS_MODE = "full" # @param ["full", "smoke"]
        '''),
        cell("code", f'''
        import base64, hashlib, sys, json, time
        from pathlib import Path
        if USE_GOOGLE_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            ROOT = Path("/content/drive/MyDrive") / PROJECT_FOLDER / "gdp_stopping"
        else:
            ROOT = Path("/content") / PROJECT_FOLDER / "gdp_stopping"
        RES = ROOT / "results" / RESULTS_MODE
        assert (RES / "episodes.csv").exists(), f"No encuentro {{RES / 'episodes.csv'}}: corre antes el notebook 21"
        PAYLOAD = "{payload}"
        SHA256 = "{digest}"
        raw = base64.b64decode(PAYLOAD)
        assert hashlib.sha256(raw).hexdigest() == SHA256, "copia del código alterada"
        moddir = Path("/content/gdp_code"); moddir.mkdir(exist_ok=True)
        (moddir / "gdp.py").write_bytes(raw)
        sys.path.insert(0, str(moddir))
        import importlib, gdp; importlib.reload(gdp)
        import numpy as np, pandas as pd
        print("código", SHA256[:12], "| resultados en", RES)
        print(json.dumps(gdp.REPLAY))
        '''),
        cell("md", "## 1. Episodios, METAR y TAF (caché)"),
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
        tafi = {a: gdp.TafIndex(gdp.fetch_taf(ROOT, a, sorted(set(years) | {min(years) - 1}))) for a in AIRPORTS}
        eps = gdp.replay_episodes(epw)
        print("episodios para la simulación:", len(eps), "| por año:", eps["year"].value_counts().sort_index().to_dict())
        print(eps["wx_type"].value_counts().to_dict(), f"| {time.time() - t0:.0f} s")
        '''),
        cell("md", "## 2. Vuelos BTS (caché)"),
        cell("code", '''
        t0 = time.time()
        months = pd.period_range(f"{min(years)}-01", f"{max(years)}-12", freq="M")
        fcache = RES / "flights_inbound.parquet"
        if fcache.exists():
            flights = pd.read_parquet(fcache)
        else:
            flights = gdp.add_air_excess(pd.concat([gdp.read_bts(gdp.fetch_bts_month(ROOT, p.year, p.month), AIRPORTS) for p in months],
                                                   ignore_index=True))
            flights.to_parquet(fcache, index=False)
        pf = gdp.program_flights(eps, flights, metar)
        arrays = gdp.episode_arrays(eps, pf)
        print("vuelos del programa:", len(pf), "| episodios con vuelos:", len(arrays),
              "| retraso atribuible (h):", round(pf["g"].sum() / 60), f"| {time.time() - t0:.0f} s")
        Hc = gdp.calibrate_H(eps, flights, metar)
        print("H calibrado (min de vuelo extra por llegada en mal tiempo tras la cancelación):", json.dumps(Hc))
        '''),
        cell("md", "## 3. Épocas de decisión y modelo de riesgo"),
        cell("code", '''
        t0 = time.time()
        epochs = gdp.build_epochs(eps, metar, tafi)
        epochs, risk_info = gdp.fit_risk(epochs, gdp.REPLAY["test_year"])
        print("épocas:", len(epochs), "| riesgo de mal tiempo en (t+30, t+150] min:", round(epochs["y_bad"].mean(), 3))
        print(json.dumps(risk_info), f"| {time.time() - t0:.0f} s")
        '''),
        cell("md", "## 4. Simulación, criterios y veredicto"),
        cell("code", '''
        t0 = time.time()
        res = gdp.replay_verdict(eps, epochs, arrays, Hc["H"])
        res.update({"code_sha256": SHA256, "H_calibration": Hc, "risk_model": risk_info})
        (RES / "replay.json").write_text(json.dumps(res, indent=1))
        show = {k: v for k, v in res.items() if k not in ("robustness", "train_total_h")}
        print(json.dumps(show, indent=1))
        print("\\nrobustez (S4):")
        print(pd.DataFrame(res["robustness"]).to_string())
        print(f"\\nVEREDICTO: {res['verdict']} | S1 {res['S1']} S2 {res['S2']} S3 {res['S3']} S4 {res['S4']} | {time.time() - t0:.0f} s")
        '''),
        cell("md", "## 5. Descripción de las políticas elegidas (prueba 2025, H y w centrales)"),
        cell("code", '''
        ch = res["chosen"]
        k = int(ch["fixed"][1:]); th = float(ch["learned"].split("_")[1])
        rules = {"fija_" + ch["fixed"]: lambda d: d["run_good"] >= k,
                 "taf_" + ch["taf"]: (lambda d: (d["good_now"] == 1) & (d["taf_bad_2h"] == 0)) if ch["taf"] == "taf_A"
                 else (lambda d: (d["taf_bad_now"] == 0) & (d["taf_bad_2h"] == 0)),
                 "aprendida": lambda d: d["p_bad"] < th}
        comp = gdp.policy_components(eps, epochs, arrays, rules, res["H_central"], res["w_central"], gdp.REPLAY["test_year"])
        comp.to_csv(RES / "replay_components.csv", index=False)
        tab = comp.groupby("policy").agg(episodios=("eid", "size"), neto_h=("net_min", lambda x: x.sum() / 60),
                                          ahorro_h=("save_min", lambda x: x.sum() / 60), extra_h=("extra_min", lambda x: x.sum() / 60),
                                          d_exposicion=("d_exposure", "sum"), antes_que_FAA=("tau_minus_C_h", lambda x: (x < 0).mean()),
                                          mediana_tau_menos_C_h=("tau_minus_C_h", "median"))
        print(tab.round(2).to_string())
        '''),
        cell("md", "Devuelve `replay.json` y `replay_components.csv` desde `results/full/`, o este notebook ejecutado."),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                     "colab": {"provenance": []}})
    OUT23.write_text(nbf.writes(nb))
    print(OUT23, digest[:12])


def build24(payload, digest):
    cells = [
        cell("md", """
        # 24 · Etapa 2b: simulación de políticas con costo de colas

        La etapa 2 (notebook 23) dio `GO_METHOD`, pero el resultado venía de cobrar un costo fijo por cada
        llegada en mal tiempo: la política aprendida casi abolía los GDP. Aquí el costo de cancelar con
        capacidad reducida sale de una **cola determinista** por intervalos de 15 min: capacidad = tasa del
        programa del FAA mientras el METAR está mal y tasa nominal del aeropuerto cuando está bien.
        Diseño y criterios fijados el 21/11/2026 antes de escribir el código (README, "Etapa 2b").

        | | Criterio (prueba 2025, IC 95 %) |
        |---|---|
        | S1 | La política aprendida ahorra frente al FAA |
        | S2 | Supera a la mejor regla fija |
        | S3 | Supera a la mejor regla TAF |
        | S4 | S1 se mantiene con w ∈ {1,5; 2; 3} y κ ∈ {0,8; 1,0; 1,2} |

        Reutiliza la caché (episodios, avisos, METAR, TAF y `flights_inbound.parquet` del notebook 23).
        Usa **CPU**; unos 30–40 minutos.
        """),
        cell("code", '''
        PROJECT_FOLDER = "air-transport-topology" # @param {type:"string"}
        USE_GOOGLE_DRIVE = True # @param {type:"boolean"}
        RESULTS_MODE = "full" # @param ["full", "smoke"]
        '''),
        cell("code", f'''
        import base64, hashlib, sys, json, time
        from pathlib import Path
        if USE_GOOGLE_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            ROOT = Path("/content/drive/MyDrive") / PROJECT_FOLDER / "gdp_stopping"
        else:
            ROOT = Path("/content") / PROJECT_FOLDER / "gdp_stopping"
        RES = ROOT / "results" / RESULTS_MODE
        for f in ["episodes.csv", "advisories_parsed.csv"]:
            assert (RES / f).exists(), f"No encuentro {{RES / f}}: corre antes el notebook 21"
        PAYLOAD = "{payload}"
        SHA256 = "{digest}"
        raw = base64.b64decode(PAYLOAD)
        assert hashlib.sha256(raw).hexdigest() == SHA256, "copia del código alterada"
        moddir = Path("/content/gdp_code"); moddir.mkdir(exist_ok=True)
        (moddir / "gdp.py").write_bytes(raw)
        sys.path.insert(0, str(moddir))
        import importlib, gdp; importlib.reload(gdp)
        import numpy as np, pandas as pd
        print("código", SHA256[:12], "| resultados en", RES)
        print(json.dumps(gdp.REPLAY_Q))
        '''),
        cell("md", "## 1. Episodios, METAR, TAF y vuelos (caché)"),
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
        tafi = {a: gdp.TafIndex(gdp.fetch_taf(ROOT, a, sorted(set(years) | {min(years) - 1}))) for a in AIRPORTS}
        eps = gdp.replay_episodes(epw)
        fcache = RES / "flights_inbound.parquet"
        if fcache.exists():
            flights = pd.read_parquet(fcache)
        else:
            months = pd.period_range(f"{min(years)}-01", f"{max(years)}-12", freq="M")
            flights = gdp.add_air_excess(pd.concat([gdp.read_bts(gdp.fetch_bts_month(ROOT, p.year, p.month), AIRPORTS) for p in months],
                                                   ignore_index=True))
            flights.to_parquet(fcache, index=False)
        adv = pd.read_csv(RES / "advisories_parsed.csv")
        print("episodios:", len(eps), "| vuelos:", len(flights), "| avisos:", len(adv), f"| {time.time() - t0:.0f} s")
        '''),
        cell("md", "## 2. Capacidad y colas"),
        cell("code", '''
        cap = gdp.airport_capacity(flights, metar, ep, adv)
        print(pd.DataFrame(cap).T.round(2).to_string())
        maps = gdp.program_rate_maps(adv, eps)
        qa = gdp.queue_arrays(eps, flights, metar, maps, cap)
        print("episodios con tasas del programa:", len(maps), "| con arreglos de cola:", len(qa), "de", len(eps))
        val = gdp.queue_validation(qa)
        print("validación del modelo de colas (mundo FAA):", json.dumps(val))
        '''),
        cell("md", "## 3. Épocas de decisión y modelo de riesgo (caché si existe)"),
        cell("code", '''
        t0 = time.time()
        ecache = RES / "epochs_replay.parquet"
        if ecache.exists():
            epochs = pd.read_parquet(ecache)
            risk_info = json.loads((RES / "epochs_replay_info.json").read_text())
        else:
            epochs, risk_info = gdp.fit_risk(gdp.build_epochs(eps, metar, tafi), gdp.REPLAY["test_year"])
            epochs.to_parquet(ecache, index=False)
            (RES / "epochs_replay_info.json").write_text(json.dumps(risk_info))
        print("épocas:", len(epochs), json.dumps(risk_info), f"| {time.time() - t0:.0f} s")
        '''),
        cell("md", "## 4. Simulación con colas, criterios y veredicto"),
        cell("code", '''
        t0 = time.time()
        res, comp = gdp.replay_verdict_q(eps, epochs, qa)
        res.update({"code_sha256": SHA256, "queue_validation": val, "capacity": cap, "risk_model": risk_info})
        (RES / "replay_queue.json").write_text(json.dumps(gdp.clean_json(res), indent=1))
        comp.to_csv(RES / "replay_queue_components.csv", index=False)
        print(json.dumps({k: v for k, v in res.items() if k not in ("robustness", "train_total_h", "capacity")}, indent=1))
        print("\\nrobustez (S4):")
        print(pd.DataFrame(res["robustness"]).to_string())
        tab = comp.groupby("policy").agg(neto_h=("net_min", lambda x: x.sum() / 60), ahorro_tierra_h=("save_min", lambda x: x.sum() / 60),
                                          extra_tierra_h=("extra_min", lambda x: x.sum() / 60),
                                          espera_vuelo_extra_h=("d_airborne_min", lambda x: x.sum() / 60),
                                          antes_que_FAA=("tau_minus_C_h", lambda x: (x < 0).mean()),
                                          mediana_tau_menos_C_h=("tau_minus_C_h", "median"))
        print(tab.round(2).to_string())
        print(f"\\nVEREDICTO: {res['verdict']} | S1 {res['S1']} S2 {res['S2']} S3 {res['S3']} S4 {res['S4']} | {time.time() - t0:.0f} s")
        '''),
        cell("md", "Devuelve `replay_queue.json` y `replay_queue_components.csv` desde `results/full/`, o este notebook ejecutado."),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                     "colab": {"provenance": []}})
    OUT24.write_text(nbf.writes(nb))
    print(OUT24, digest[:12])


if __name__ == "__main__":
    main()

# Weather recovery and ground delay program termination

Code and data for the paper *Ground delay program termination under weather uncertainty: An empirical analysis of eight U.S. airports*.

We reconstruct every ground delay program (GDP) at eight major U.S. airports (ATL, BOS, EWR, JFK, LGA, ORD, PHL, SFO) from January 2023 to December 2025. The programs come from public FAA ATCSCC advisories and are linked to airport weather (METAR), terminal aerodrome forecasts (TAF) and BTS on-time flight records. Using these episodes, we measure four things:

- the ground delay incurred after the weather has recovered, net of a baseline of comparable flights operated without a program;
- how often bad weather returns after recovery;
- how often a cancelled program is followed by a new GDP or ground stop;
- how much the TAF tells about that risk.

Only public data are used.

## Repository layout

| Path | Content |
|---|---|
| `src/gdp.py` | Advisory parsing, episode reconstruction, METAR/TAF features, flight linkage, recovery and relapse definitions |
| `src/paper.py` | Non-GDP baseline and attributable delay, Kaplan-Meier relapse curves, TAF reliability, ground stops after cancellation, trade-off curve, flight-to-program assignment, alternative baseline, concentration, cancellation outcomes and program-status models |
| `tests/` | Unit tests on synthetic fixtures and real advisory layouts (`python -m pytest tests`) |
| `notebooks/` | Colab notebooks that reproduce the results, in run order (below) |
| `notebooks/supplementary/` | Two counterfactual cost models that failed validation; referred to in the Discussion |
| `data/` | Reconstructed GDP episodes, 2023 to 2025, with a data dictionary |
| `results/` | Outputs of notebooks 03, 04 and 06 to 09 used in the paper |
| `scripts/figures_gdp_paper.py` | Figure code used by notebook 05 |
| `scripts/figures_manuscript.py` | Draws the manuscript figures from the files in `data/` and `results/` |
| `scripts/revision_checks.py` | Recomputes the summary figures reported in the paper from the files in `data/` and `results/` |
| `docs/analysis_log.md` | Decision rules fixed before each analysis was run |

## Reproducing the results

The notebooks are self-contained: each one embeds the exact version of `src/` with which its results were produced and checks its SHA-256 hash. The files in `src/` are the latest versions, a superset of the embedded ones. They download public data and cache it in Google Drive, under `MyDrive/<PROJECT_FOLDER>/gdp_stopping/`. Run them on a CPU runtime, in this order:

1. `01_reconstruct_episodes_weather_flights.ipynb` builds the episode table from the advisories, METAR features with a station ring for convection, and BTS flights.
2. `02_taf_relapse_models.ipynb` adds TAF features and fits the relapse models.
3. `03_attributable_delay_relapse_survival_taf.ipynb` computes the baseline and attributable delay, the relapse survival curves, the TAF reliability analysis and the episode dataset.
4. `04_ground_stops_and_tradeoff.ipynb` parses the ground stops issued after cancellation and builds the termination trade-off curve.
5. `05_figures.ipynb` draws the manuscript figures from the summaries embedded in it, with no download.
6. `06_delay_elapsed_after_confirmation.ipynb` counts only the minutes of departure delay that elapsed after recovery onset and after its confirmation.
7. `07_robustness_and_extended_analyses.ipynb` rebuilds the flight records with carrier, distance and taxi-out, refines the assignment of flights to programs, reports every delay share with a single truncation rule, compares the baseline with a gradient-boosted model, and adds the concentration, same-population cancellation, program-status and temporal-validation analyses.
8. `08_delay_elapsed_since_recovery_curve.ipynb` traces the cumulative delay that elapsed after recovery onset as a function of elapsed time, with the selection and truncation rule of notebook 07.
9. `09_further_sensitivity_and_timing_checks.ipynb` counts delay from program issue, checks the timing of the eligibility condition, evaluates the forecast models on programs still active at the prediction time, and recomputes the main intervals with a bootstrap over calendar days.

The summary figures reported in the paper (sample sizes, delay shares, delay elapsed after confirmation, relapse by program status, test-year AUCs with paired bootstrap intervals, and the robustness and extended analyses of notebook 07) can be checked without Colab:

```
pip install numpy pandas scikit-learn
python scripts/revision_checks.py
```

## Data sources

- FAA ATCSCC advisory database: https://www.fly.faa.gov/adv/adv_list
- Iowa Environmental Mesonet ASOS/METAR and TAF archives: https://mesonet.agron.iastate.edu
- Bureau of Transportation Statistics, Reporting Carrier On-Time Performance: https://www.transtats.bts.gov

## Citation

Domínguez-Monterroza, A.R. Ground delay program termination under weather uncertainty: An empirical analysis of eight U.S. airports. Manuscript under review.

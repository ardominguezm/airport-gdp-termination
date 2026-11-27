# GDP episodes 2023-2025 (8 US airports): data dictionary

Reconstructed from public FAA ATCSCC advisories (fly.faa.gov), IEM METAR/TAF and BTS on-time data.

| Column | Description |
|---|---|
| `ctl` | Airport (FAA identifier) under the GDP |
| `issue_utc` | UTC time of the first implementing advisory |
| `start` | UTC program start (first advisory period start) |
| `initial_end` | UTC planned end in the first advisory |
| `planned_end_at_end` | UTC planned end in the last program advisory before termination |
| `actual_end` | UTC cancellation time (GDP CNX PERIOD start) or planned end if the program expired |
| `outcome` | cnx (cancelled), expired, open_at_end, cnx_orphan |
| `condition` | Impacting condition text from the advisory |
| `wx_type` | thunderstorm, ceiling_vis, wind, other (parsed from the condition) |
| `weather` | True if the condition is weather |
| `n_updates` | Number of revision/extension advisories |
| `n_ext` | Number of extensions of the planned end |
| `n_red` | Number of reductions of the planned end |
| `first_rate` | Program rate in the first advisory (arrivals per hour) |
| `slack_h` | Planned end minus actual end (h); 0 for expired programs |
| `early` | Cancelled at least 1 h before the planned end |
| `duration_h` | Actual end minus start (h) |
| `bad_at_start` | Bad weather (by type) within 1 h of the start in METAR (+ station ring for storms) |
| `R` | UTC first sustained (60 min) good-weather observation after the start |
| `lag_h` | Actual end minus R (h) |
| `relapse_R` | Bad observation within 2 h after the 60-min recovery window (1/0) |
| `n_flights` | Inbound BTS flights scheduled within the program and departed before its end |
| `gd_min` | Ground (departure) delay of those flights, min, clipped at 0 |
| `gd_attr_min` | Same, minus the non-GDP baseline (destination x month x local hour) |
| `post_min` | Ground delay of flights that departed after R |
| `post_attr_min` | Same, minus the non-GDP baseline |

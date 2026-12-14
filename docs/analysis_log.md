# Analysis log

Each decision rule below was written down before the corresponding analysis was run on the real data. Code comments in `src/` that mention "README" or "pre-registered" refer to these entries.

## Reconstruction and descriptive questions (notebook 01)

- An episode starts with the first non-proposed program advisory for an airport. It ends at the start of the GDP cancellation period, or at the planned end if no cancellation is issued.
- The planned end is the end of the period in the last program advisory before cancellation. The end of the cancellation period is not used, because it differs from the planned end in 98% of cancellations.
- An observation is good when all of the following hold:
  - ceiling at least 3,000 ft;
  - visibility at least 5 statute miles;
  - gusts below 30 kt;
  - no thunderstorm reported.
- For thunderstorm programs, an observation also requires no thunderstorm, vicinity thunderstorm or convective cloud in the previous 60 minutes at a ring of nearby ASOS stations within about 50 nautical miles.
- Recovery time R is the first good observation after the start that is followed by 60 minutes of good observations. An episode is interpretable when the weather relevant to its type was bad within one hour of the start.
- Relapse after R is any bad observation in the two hours after the 60-minute recovery window.

## TAF information (notebook 02)

- Relapse events: good-weather observations during interpretable episodes, with bad weather within the next two hours as the outcome.
- Models: logistic regression and gradient-boosted trees, with and without TAF features. Training years 2023 to 2024; test year 2025.

## Attributable delay, relapse survival, TAF reliability (notebook 03, specified 24 Nov 2026)

1. **Baseline.**
   - Comparison flights: arrivals to the same airport scheduled more than 3 h from any GDP at that airport (any cause), with good METAR at the scheduled arrival.
   - Baseline value: their mean departure delay truncated at zero, by airport × year-month × local hour. If a cell has fewer than 20 flights, use airport × local hour.
   - Attributable delay = observed truncated delay − baseline, flight by flight.
   - Variant: the smaller of departure delay and NAS delay.
   - **Rule:** the post-recovery claim is retained if the post-R share of attributable delay is at least 10% with a 95% bootstrap lower bound above zero. Otherwise it is reported as a descriptive upper bound.
2. **Relapse survival.**
   - Kaplan-Meier estimates from R + 60 min, right-censored at 6 h, by airport and by type. Log-rank tests among groups with at least 15 episodes.
   - Comparison origin: the first good observation.
3. **TAF reliability.** Same events, models and split as notebook 02. Quantile reliability diagram, Brier score, Brier skill score against training climatology, and expected calibration error. Descriptive, with no decision threshold.
4. **Episode dataset** with a data dictionary.

## Ground stops after cancellation and trade-off curve (notebook 04, specified 25 Nov 2026)

1. **Re-intervention.**
   - For each cancelled weather GDP: a new GDP or a ground stop (advisory issue time) at the same airport within 2 h and within 6 h.
   - Split by type, by airport, and by whether METAR bad weather returned within 6 h.
   - Background: the share of random 6-h windows on days without any GDP, starting at the same local hours, that contain a ground stop.
   - **Rule:** if re-intervention within 6 h is at least twice the background and higher when METAR bad weather returns, the reading is "renewed restrictions are handled with ground stops". Otherwise it is "METAR relapse overstates operational relapse".
2. **Trade-off curve.**
   - For waits w from 0 to 240 min after R:
     - attributable delay of flights departing in [R, min(R + w, end)];
     - the two-hour relapse probability for a program ended at R + w, among episodes whose weather stayed good over [R, R + w].
   - Values for w < 60 min are mechanically low because R uses a 60-minute look-ahead.

## Delay elapsed after recovery and confirmation (notebook 06, specified 27 Nov 2026)

- For a program flight with scheduled departure s, actual departure a and delay d, the delay that elapsed after time T is min{d, max(0, a − max(s, T))}, evaluated at T = R and at the confirmation time C = R + 60 min.
- The adjusted version subtracts the flight's baseline from that amount, floored at zero, so the usual delay is assigned to the latest minutes of waiting.

## Robustness and extended analyses (notebook 07, specified 11 Dec 2026)

1. **Flight records.** Rebuilt from the cached BTS files with carrier, tail number, distance, day of week, taxi-out time and the delay-cause fields. The rows and the departure-delay total must match the file used by notebooks 03 to 06.
2. **Assignment of flights to programs.**
   - A flight belongs to a weather program when it was not cancelled and was scheduled to arrive between the program start and its planned end.
   - Flights that departed before the program was issued are excluded (airborne or already released at implementation).
   - A flight that falls within the windows of two programs at the same airport is kept only in the earlier one.
   - Where the first program advisory states a departure distance scope, flights whose distance exceeds it are excluded. Facility-based scopes are recorded but not applied, because the origin-to-center mapping is not part of the public data used.
   - Flights that departed after the program ended are kept. Delay is counted only up to the program end: d_P = max(0, min(a, end) − s), and the delay elapsed after T is max(0, min(a, end) − max(s, T)).
   - Reported variants: the selection of notebooks 03 to 06 (flights that departed by the program end, no other exclusion), the main selection above, and the main selection restricted to flights that departed by the program end.
3. **Delay shares with one truncation rule.** For the full delay of flights departing from R, the delay elapsed after R and the delay elapsed after C:
   - observed share: observed delay of the measure over total observed delay;
   - net-excess ratio: adjusted delay of the measure over the sum of (d_P − b) across flights, as in notebooks 03 and 06;
   - positive-excess share: adjusted delay of the measure over the sum of max(0, d_P − b). Numerator and denominator are both truncated at zero flight by flight, so the share lies between 0 and 100%.
   - The observed and positive-excess shares are the primary indicators; the net-excess ratio is reported for continuity.
   - Episode bootstrap, 2,000 resamples, seed 11, for every share and every per-airport interval.
4. **Runway proxy.** Actual departure shifted by the flight's taxi-out time minus the median taxi-out for its origin and month among the comparison flights. Scheduled departure unchanged.
5. **NAS measure.** Diagnostic counts of program flights with departure delay but no cause fields (BTS reports causes only for arrivals 15 min or more late). The NAS variant is kept as a complementary indicator.
6. **Alternative baseline.** Gradient-boosted regression of truncated departure delay on destination, origin, carrier, local hour, day of week, month, year, scheduled block time and distance, fitted on the comparison flights. Out-of-fold comparison with the cell-mean baseline using five folds by calendar week (MAE, RMSE, R²). Delay shares recomputed with the predicted baseline.
7. **Concentration.** Shares of positive-excess delay after removing the 1%, 5% and 10% of episodes with the largest contribution; number of episodes carrying 50% and 80%; per-episode share distribution and its mean against the pooled share; profile of the top 10% of episodes (airport, type, season, duration, slack, time from C to cancellation, flights, local hour of C, relapse rate).
8. **Cancellation outcomes in one population.** For each cancelled weather program, with the same origin (cancellation time) and horizons of 2, 4 and 6 h:
   - adverse weather within h, split into persistence (the last observation in the 90 min before cancellation was adverse) and reappearance (it was favorable and an adverse observation followed);
   - a new GDP or ground stop within h, and each separately;
   - contingency tables, conditional rates and Fisher's exact test.
9. **Program status at confirmation.** One row per interpretable episode. Outcome: adverse weather in the 2 h after C. Nested logistic regressions: status only; plus airport, type and season; plus METAR state at C (z, adverse observations in 3 h, thunderstorm in 3 h, 1-h change), TAF terms at C (adverse within 2 h, temporary or probabilistic adverse groups, minimum forecast condition, TAF missing) and local hour. Standard errors clustered by calendar day; likelihood-ratio test of status given the other terms. The status coefficient is read as predictive, not causal.
10. **Temporal validation of the TAF models.** Same features and hyperparameters as notebook 02. Splits: train 2023, test 2024; train 2023 to 2024, test 2025. AUC with paired bootstrap differences, Brier score and skill score against the training-period frequency. No model choice is made on a test year.
11. **Counts for tables and figures.** Program types including other weather and the share of programs in the main analysis, by airport; numbers at risk, events and censored observations at hourly marks for the survival curves, overall and by type; new GDPs and ground stops separately, by type, by airport and by weather after cancellation.

## Delay elapsed since recovery onset, by elapsed time (notebook 08, specified 11 Dec 2026)

- Cumulative delay that elapsed between R and R + t, t from 0 to 24 h in 15-minute steps, for the main flight selection of notebook 07, with waiting counted up to the program end.
- Adjusted curve: the usual delay b is assigned to the latest minutes of each flight's counted waiting, so the excess interval is [S, min(D, E) − b]. At large t the curve equals the positive-excess delay elapsed after R, and its increase beyond t = 60 min equals the positive-excess delay elapsed after C.
- Also reported: observed curve and the number of programs still active at each time.

## Further sensitivity and timing checks (notebook 09, specified 14 Dec 2026)

1. **Delay counted from program issue.** Sensitivity in which each flight's delay is counted from the later of its scheduled departure and the issue time of the first program advisory: d = max(0, min(D, E) − max(S, I)) and w(T) = max(0, min(D, E) − max(S, I, T)). Baseline unchanged.
2. **Timing of the eligibility condition.** For each prediction time (first favorable observation, R and C), an episode is flagged when no adverse observation in the eligibility window [start − 1 h, start + 1 h] occurred at or before that time. TAF models are refitted without flagged episodes.
3. **Programs still active at the prediction time.** At the first favorable observation and at C: (a) the models fitted on all episodes evaluated on the active programs of the test year; (b) models fitted and tested on active programs only, when the test year has at least 15 and the training years at least 30 active episodes. Same features, hyperparameters and splits as notebook 07.
4. **Bootstrap over calendar days.** Calendar day of the program start in Eastern time; 2,000 resamples of days, seed 11 (2026 for AUC differences). Applied to the delay shares, the 2-h recurrence after C by program status, the Kaplan-Meier 2-h estimates, the rates of new restrictions after cancellation, the 6-h restriction rates by adverse weather after cancellation and the test-year AUC differences.
5. **Contingency tables** of adverse weather and new restrictions after cancellation at 2, 4 and 6 h, with counts by persistence, reappearance and no adverse weather.

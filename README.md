# NFL Combine ↔ Career Lab

An interactive Streamlit workbench for exploring how NFL Combine testing and tracking relate to player careers. It reads player, draft, combine, tracking, game, and career data from a PostgreSQL database.

## Requirements and setup

The app expects a PostgreSQL database with the public tables `players`, `games`, `player_play`, `player_career_successes`, `combine_results`, `combine_tracking`, and `game_tracking_2023`, `game_tracking_2024`, and `game_tracking_2025`. The workspace includes `create_postgres_tables.sql` for creating the tables; load the corresponding CSV data after creating them.

Install the app dependencies and launch it from the project directory:

```bash
pip install -r requirements2.txt
streamlit run app2.py
```

Connect in the sidebar, or provide credentials using `PGHOST`, `PGPORT`, `PGDBNAME`, `PGUSER`, and `PGPASSWORD`. You can also create `.streamlit/secrets.toml`:

```toml
[postgres]
host = "localhost"
port = "5432"
dbname = "NFL"
user = "postgres"
password = "..."
```

The app performs read-only database work. The SQL console accepts read queries and applies a configurable result row limit.

## Start with the sidebar

Sidebar settings define the cohort and apply throughout the analysis tabs:

- **Career definition:** Set the last season represented in the data. Choose which per-season, starting-rate, snap, All-Pro, and Pro Bowl measures contribute to the success index.
- **Tracking drills:** Optionally add per-drill speed, acceleration, angle, duration, and distance summaries to the player dataset. These become available in applicable pickers and analyses.
- **Filters:** Narrow by draft year, position group and position, draft status and round, overall-pick range, college conference, weight range, minimum career games active, or require selected combine/tracking measures to be present.

All tabs use the filtered player cohort unless they explicitly ask for a further subset. The caption beneath the sidebar reports the number of matching players and coverage for career and 40-yard tracking data.

## Analysis tabs

### Dashboard builder

Use this tab to assemble a reusable, multi-panel view of the current cohort. Choose **Add panel** and configure one of seven panel types: scatter, histogram, box/violin, aggregated bar, 2D binned heatmap, correlation heatmap, or top-N table. Available controls depend on panel type and include variables, grouping/color, aggregation, bins, trends, and minimum sample size. Load a preset to start with a common question; edit, reorder, duplicate, remove, or set panels to full width. Download a layout as JSON and upload it later to restore it.

### Relationship finder

Scan selected groups of combine, tracking, and game-tracking features against career outcomes. Choose Spearman or Pearson correlation, a minimum pairwise sample size, and optionally run separate scans by position group. The results include raw correlations and, optionally, correlations controlling for log draft pick. Use the FDR-significance filter to focus on pairs that survive Benjamini–Hochberg correction, then select a result to inspect its scatter plot. This is useful for finding candidate relationships to investigate, not for establishing causality.

### Correlation matrix

Build a pairwise matrix from selected metric groups: combine results, derived ratios/indices, 40-yard tracking, selected-drill tracking, NFL game tracking, career outcomes, and draft context. Choose the cohort scope, Spearman or Pearson method, minimum sample size, and whether to residualize metrics against log draft pick. Hover over cells for sample counts; optionally annotate values and download both the matrix and pair counts as CSV. Pairwise-complete samples can differ from cell to cell.

### Cohorts

Compare career outcomes across quantiles of a selected combine or tracking feature. Choose an outcome, number of quantiles, and whether to form quantiles across all players, within position, or within position group. The chart compares average outcomes (and sample uncertainty); the tab also reports a Mann–Whitney comparison of top and bottom quantiles when sample sizes permit. Use this to examine threshold or gradient patterns while accounting for position-specific measurement ranges.

### Model & hidden gems

Choose a career target, random forest or gradient boosting, minimum feature coverage, and whether to add position-group indicators. Compare feature sets such as draft pick only, combine percentiles, tracking, and combinations of these. **Run models** to get five-fold cross-validated R², compare permutation importance for a selected model, and inspect players whose observed target is above or below the model prediction. These residuals identify unusual outcomes relative to the selected predictors; they are not scouting grades or causal estimates.

### Player profile

Choose a player from the filtered cohort to inspect identity and draft details, key combine/tracking/career values, and available combine and career statistics. Select a combine feature to see the player against the cohort distribution. Where data exists, select a combine drill and plot its path, speed, or acceleration; select game plays to inspect the player's in-game path or time series and per-play summary. Use this tab to move from cohort-level findings to an individual record.

### Tracking viewer

Choose a combine drill and up to six players who have data for that drill. Overlay attempts on the field path and compare speed or acceleration against time. The table below the charts provides selected player and career context. Use this for direct movement comparisons; it shows tracked attempts, not just official combine times.

### Cut mechanics

Select tracked drill types and position groups to detect candidate change-of-direction events from combine x/y coordinates. The tab summarizes detected apex count, kinetic-energy retention, and re-acceleration, with a player table and plots of paths, angular velocity, and speed for up to six selected players. Its logistic-regression section estimates out-of-fold probability of reaching 10 career starts from event-level averages, combine weight, and draft pick. Use it to explore movement mechanics in tracked agility and positional skill drills; events are algorithmically detected and should be checked against the plotted tracks.

### Cox survival

Fit a lifelines Cox model for a selectable event: reaching a career-games-started threshold, reaching a career-snap threshold, NFL participation dropout, reaching a tracked `ball_snap` threshold, or recurrent tracked-snap events. Choose covariates from future-combine-compatible combine and tracking fields; draft-pick fields are excluded because they are unavailable for new prospects. The model can be stratified by position group, exact position, or no stratum. Covariates include within-position z-scores for weight and combine tracking features, plus peak momentum (`mass × speed`, kg·m/s) and peak force proxy (`mass × acceleration`, N).

Career-total milestone events use career games active as an approximate duration; their crossing times are not recorded. Participation dropout and tracked-snap endpoints use observed team-game durations from the games/tracking data. Outputs include the fitted model summary, standardized beta coefficients, hazard ratios and confidence intervals, Harrell C-index, survival curves by modeled risk, available-case checkpoint AUC/Brier metrics, and a per-position candidate ranking. Fit requirements enforce minimum complete-case and event counts.

The outputs include hazard-ratio forest plots with confidence intervals and martingale-residual diagnostics for static Cox fits. The recurrent option uses an Andersen-Gill start/stop counting-process table with one event at each successive tracked-snap band. It divides the maximum observed per-player tracked snap count into `k` bands; `n` is the nominal snaps-per-band width. Recurrent results report fitted coefficients, event-count/intensity diagnostics, and player-level mean partial-hazard rankings; they are recurrent event-intensity scores, not one-time event probabilities.

The final fitted model, median imputation values, scaler, feature list, stratum, event, and ranking horizon are available for download as a pickle. The tab also supports one-player inference and prospect ranking from a CSV. Use either **Exclude incomplete rows** or **Median impute + coverage flag** for selected tracking covariates. These estimates are exploratory and in-sample unless independently validated on holdout or future prospects.

### Participation survival

Compare pooled lifelines Cox models for traditional combine measurements, combine-tracking-derived features, and both feature groups together. The participation history is built from distinct `player_play` player/game appearances joined to `games`, retaining each season/week. The last appearance is labeled a dropout event when it occurs before the final covered season; participation in the final covered season is right-censored. The duration clock uses 22 week slots per season, places postseason weeks after regular-season weeks, and includes gaps between appearances. Position groups are stratified for separate baseline hazards while feature effects are pooled.

The tab reports model comparison, standardized beta coefficients and hazard ratios, Harrell C-index, predicted survival curves, available-case checkpoint AUC/Brier scores, and candidate rankings within each listed position. Candidate rankings include partial-hazard scores and lifelines martingale residuals. For Cox duration `T`, censored and event endpoints use distinct team games observed since the player's draft year, rather than elapsed calendar weeks. These are apparent/in-sample metrics; player-play presence is a participation proxy, not an official roster-status feed, and the final-season rule does not establish a contract or roster exit.

After a model is fitted, the **Infer on a new player** form uses the selected model's feature set, median imputation, and standardization to predict the player's partial hazard and survival/event probability at the ranking horizon. Position group should match the strata used by the fitted model.

For selected tracking covariates, choose **Exclude incomplete tracking rows** to fit complete cases or **Median impute + coverage flag** to retain players and add `has_tracking_coverage`. A prospect CSV can be uploaded after fitting; it may include `display_name`, `position` or `combine_position`/`nfl_position`, and the selected model's combine/tracking feature names. Missing model features are median-imputed, and each position receives a separate eligibility ranking.

The event selector also supports **Reaching N tracked ball snaps**. It counts `ball_snap` markers in the 2023–2025 game-tracking tables, finds the first observed season/week where cumulative tracked snap events reach the selected threshold, and right-censors players who do not reach it. This is a tracked-play milestone, not an official career snap total or starter count. A player with only one tracked play file may have incomplete coverage.

### Jerk & spectrum

Choose combine or NFL game tracking, position groups, and (for combine data) a drill; select up to six players and up to eight runs/plays. Plot distance, speed, acceleration, or jerk over time, review per-run summaries, and inspect a detrended power spectrum for one track. The tab also compares averaged spectral features with a selected career outcome using a correlation and scatter plot. This is useful for exploratory movement-signal comparisons; the selected-player sample can be small and spectral measures are not direct measures of player quality.

### SQL console

Use the table/column browser to inspect actual PostgreSQL names, then write a read query and set the maximum result rows. Results can be downloaded as CSV. For numeric results, the **Quick chart** expander builds a bar, line, or scatter plot from chosen columns. The app table uses convenient aliases such as `position`, `height`, and `weight`; the browser shows database names such as `players.nfl_position` and `combine_results.combine_height`.

### Data

Inspect the filtered one-row-per-player master dataset. Choose columns to display, download the cohort as CSV, and review the 25 features with the highest missing-data share. This is a useful handoff point for external analysis and for checking whether missingness may limit a selected comparison.

## Derived columns

- **Combine:** `bmi`, `speed_score`, `burst` (vertical plus broad jump), `agility_sum` (three-cone plus shuttle), `age_at_draft`, `height_weight_ratio`, `ape_index` (wingspan divided by height), and `hand_arm_ratio`. `*_pct` columns are position-relative percentiles; higher is better, with timed tests inverted. BMI uses the standard pounds/inches conversion.
- **40-yard tracking:** Best tracked attempt, `PLAYER` rows only: maximum speed and acceleration, speed at one/two seconds, elapsed times to 10/20/30/40 yards, splits, speed hold, maximum turn angle, and mean/minimum speed and acceleration. Timing starts at the first frame with speed above 1 yd/s, so it differs from official gun-start timing. Maximum turn angle is the largest circular direction change between adjacent frames.
- **Selected-drill tracking:** When enabled in the sidebar, summaries retain the general extrema/means and add task-specific features: route/coverage drills get distinct sharp-turn count, speed retention through turns, and path efficiency; agility drills get turn count, turn-speed retention, and path efficiency; OL/DL drills get first-half-second acceleration and path efficiency; 40-yard attempts get early acceleration and final-quarter speed retention. Turn episodes count entries into >=45-degree frame turns, and path efficiency is endpoint displacement divided by traveled path length. These are trajectory summaries, not labeled play outcomes. `DRILL_ALIASES` in `nfl_data.py` merges names treated as renames (for example, `LINE` and `LINE_DRILL`).
- **Position-adjusted & size/explosiveness:** Weight and tracking features also have within-position z-scores (`*_z`). `peak_momentum` is mass (kg) × top speed (m/s); `peak_force_proxy_n` is mass (kg) × peak acceleration (m/s²). The force feature is a proxy because peak speed and peak acceleration may occur at different moments.
- **NFL game tracking (2023–2025):** Per-player speed/acceleration extrema, direction change, maximum and mean play distance, and speed/acceleration averages weighted equally by play. Tracked game and play counts are included because player exposure varies.
- **Jerk and spectrum:** Jerk is the time derivative of acceleration (`yd/s³`), estimated from adjacent samples within each attempt/play. Spectrum analysis linearly detrends and resamples each track at its median frame interval before computing a periodogram; player-level features average across selected tracks.
- **Change of direction:** Candidate apexes pair a local maximum in absolute angular velocity from unwrapped x/y heading with the nearest local speed minimum. Coordinate speed is converted from yd/s to m/s and combine weight from lb to kg for kinetic energy in joules. Entry speed is interpolated 0.3 seconds before the apex; braking covers entry to apex, re-acceleration the following 0.5 seconds, and turn-efficiency duration integrates time below 60% of entry speed.
- **Career:** Raw totals, per-season rates, `start_rate`, `all_pro_pts`, and `success_index`. The success index is the mean percentile within position and draft year across the selected sidebar metrics.

## Caveats

- Draft classes are 2023–2025; newer classes have limited time to accumulate career outcomes. Per-season normalization and the last-season setting help with exposure but do not remove uncertainty.
- Undrafted players receive a filled pick after the last drafted pick for modeling (`pick_filled`, `log_pick`).
- Pairwise correlations are exploratory and many feature/outcome pairs may be tested. Prefer findings that survive FDR correction, draft-pick adjustment, and replication across cohorts or draft years.
- Combine, tracking, and career data can have substantial missingness. Check sample counts and the Data tab before interpreting model or chart results.
- Neither cut detection nor the survival milestone models provide contract, roster-exit, or causal outcomes absent from the source database.

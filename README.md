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

Fit a Cox proportional-hazards model for reaching a selected career-start threshold, using career games active as the follow-up scale. Choose tracked combine drill types, position groups, the starter threshold, a ranking horizon, and covariates. Covariates include detected cut-event count and kinematic measures (energy retention/loss, angular speed, braking, re-acceleration, turn efficiency); combine measurements (height, weight, hand size, arm length, wingspan, 40-yard time, vertical jump, broad jump, three-cone, short shuttle, bench reps, speed score, burst, agility sum); and overall draft pick. Vertical and broad jump are combine results, not tracking drill types.

The outputs include standardized hazard ratios and confidence intervals, a Harrell C-index, milestone-free survival curves by modeled risk, available-case checkpoint AUC/Brier metrics, and a candidate ranking at the chosen horizon. Fit requirements enforce minimum complete-case and event counts. This model is an aggregate-data milestone proxy: career totals do not provide event-crossing dates, roster exits, starter-loss events, or contract outcomes. It does not estimate true roster-exit hazard or second-contract probability; the checkpoint metrics are in-sample, available-case estimates and are not IPCW-adjusted.

### Jerk & spectrum

Choose combine or NFL game tracking, position groups, and (for combine data) a drill; select up to six players and up to eight runs/plays. Plot distance, speed, acceleration, or jerk over time, review per-run summaries, and inspect a detrended power spectrum for one track. The tab also compares averaged spectral features with a selected career outcome using a correlation and scatter plot. This is useful for exploratory movement-signal comparisons; the selected-player sample can be small and spectral measures are not direct measures of player quality.

### SQL console

Use the table/column browser to inspect actual PostgreSQL names, then write a read query and set the maximum result rows. Results can be downloaded as CSV. For numeric results, the **Quick chart** expander builds a bar, line, or scatter plot from chosen columns. The app table uses convenient aliases such as `position`, `height`, and `weight`; the browser shows database names such as `players.nfl_position` and `combine_results.combine_height`.

### Data

Inspect the filtered one-row-per-player master dataset. Choose columns to display, download the cohort as CSV, and review the 25 features with the highest missing-data share. This is a useful handoff point for external analysis and for checking whether missingness may limit a selected comparison.

## Derived columns

- **Combine:** `bmi`, `speed_score`, `burst` (vertical plus broad jump), `agility_sum` (three-cone plus shuttle), `age_at_draft`, `height_weight_ratio`, `ape_index` (wingspan divided by height), and `hand_arm_ratio`. `*_pct` columns are position-relative percentiles; higher is better, with timed tests inverted. BMI uses the standard pounds/inches conversion.
- **40-yard tracking:** Best tracked attempt, `PLAYER` rows only: maximum speed and acceleration, speed at one/two seconds, elapsed times to 10/20/30/40 yards, splits, speed hold, maximum turn angle, and mean/minimum speed and acceleration. Timing starts at the first frame with speed above 1 yd/s, so it differs from official gun-start timing. Maximum turn angle is the largest circular direction change between adjacent frames.
- **Selected-drill tracking:** When enabled in the sidebar, summaries include maximum speed/acceleration/turn angle, mean and minimum speed/acceleration, shortest duration, and mean distance. `DRILL_ALIASES` in `nfl_data.py` merges names treated as renames (for example, `LINE` and `LINE_DRILL`).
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

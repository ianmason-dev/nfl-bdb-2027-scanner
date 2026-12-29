# Beyond the Stopwatch: WR/DB Combine Movement Scanner

This project builds a compact, reproducible scanner for NFL Big Data Bowl 2027. It compares Combine sensor movement profiles with first-season NFL outcomes for wide receivers and defensive backs.

## Files

- `analyze.py` reads the competition archive and writes prospect profiles, attempt-level Combine measures, rookie outcomes, historical comps, game-tracking movement, and a newest-class validation summary.
- `writeup_draft.md` is the current competition writeup draft and analysis plan.
- `scanner_notebook.ipynb` is the self-contained Kaggle notebook version. Add the competition archive or extracted CSVs as notebook input.
- `outputs/` contains generated tables and figures from the local archive.

## Run locally

```bash
python -m pip install -r requirements.txt
python analyze.py /path/to/nfl-big-data-bowl-2027.zip
```

The script uses pandas, NumPy, scikit-learn, SciPy, and Matplotlib. It reads the CSV files directly inside the zip and does not expand the large game tracking files.

## Outcome definitions

- **WR rookie score:** average of within-draft-class standardized log route count, target rate, and yards per route. Prospects without rookie play rows receive zero route, target, and receiving production rather than being omitted.
- **DB rookie score:** within-draft-class standardized log count of defensive player-play rows. Prospects without rookie defensive rows receive zero usage. This measures early role and deployment, not coverage quality.
- **Validation:** fit on 2023 and 2024 classes, evaluate on the 2025 class. Ridge regularization is selected using 2023-to-2024 validation. Compare traditional Combine results with traditional results plus four position-drill sensor measures. Bootstrap bands show training-sample instability and are not calibrated player prediction intervals.

The model uses four position-specific movement measures: WR route drills and DB backpedal/transition, W, and box drills. Speed is smoothed over three frames; acceleration/deceleration uses 0.3-second windows, and direction change is a separate trait. Features are standardized within draft year, position, and drill name before drill families are combined. 40-yard top speed stays on the scorecard but is excluded from the model because it strongly tracks traditional 40 time. The 3-cone and short-shuttle tracking summaries also stay visible but are excluded from prediction because coverage is only about 22–39% by cohort.

The direct transfer layer uses rookie pass-play tracking from ball snap through pass forward. It measures WR movement on tracked routes and DB movement on defensive plays with a coverage assignment. Players with no qualifying tracked pass plays are omitted from movement correlations, while their Combine and rookie outcome rows remain in the scanner profile. `movement_transfer_results.csv` reports within-class Spearman estimates and class-stratified Fisher-z pooled estimates with player-bootstrap 95% intervals; the player-level and play-level metrics are in `rookie_game_movement.csv` and `rookie_game_movement_plays.csv`.

In the notebook, `scan_prospect(query)` looks up a WR or DB by NFL ID or name fragment, shows the Combine scorecard, lists the three closest sensor profiles from earlier draft classes, and displays the held-out forecast when one is available.

## Current limits

The archive contains 229 WR/DB Combine prospects across three draft classes and no QB Combine cohort. Every prospect is included in the rookie outcome table; no rookie play rows count as zero recorded usage. DB game outcomes support a role scan more strongly than a coverage-quality scan. Results should be presented as exploratory and relative to the included cohorts.

The updated held-out 2025 comparison is in `outputs/heldout_2025_validation.csv`. Adding position-drill sensors slightly lowers WR MAE but weakens its rank correlation; it raises DB MAE while improving rank correlation modestly. The direct transfer table shows little WR rank persistence, while DB Combine braking is inversely associated with rookie pass-play braking in the pooled sample; inspect per-class estimates and uncertainty before using it. Treat the scan as a historical comparison aid, not a validated predictor.

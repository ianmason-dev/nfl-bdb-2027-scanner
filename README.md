# Beyond the Stopwatch

## Testing whether Combine movement carries into NFL play for WRs and DBs

[Open the judge-facing project site](https://ianmason-dev.github.io/nfl-bdb-2027-scanner/)

![Beyond the Stopwatch — Combine movement to NFL pass-play tracking](assets/cover.svg)

The NFL Combine measures athletes in controlled drills. NFL football asks them to move in response to routes, opponents, and the ball. This project asks whether movement patterns seen at the Combine show up again during a player's rookie season.

The scanner links 2023–2025 Combine tracking with rookie NFL pass-play tracking. It builds comparable movement profiles for wide receivers (WRs) and defensive backs (DBs), then checks whether a player's relative movement traits persist from the drill setting to game situations. It also gives scouts a way to search for a prospect, inspect their movement profile, and find earlier prospects with similar sensor measurements.

The goal is to make a useful scouting question easier to investigate—not to claim that a Combine score can guarantee NFL success.

## What the analysis found

- **WR movement rankings showed little carryover.** Across braking, re-acceleration, direction change, and path efficiency, pooled Combine-to-game associations were close to zero.
- **DB braking is a potential film-review flag.** Combine braking rank was inversely associated with rookie pass-play braking rank (Spearman ρ = −0.386; 95% player-bootstrap interval −0.597 to −0.157; 86 players). The association varied across draft classes, so it is an exploratory lead rather than a stable scouting rule.
- **The sensor features did not consistently improve rookie outcome forecasts.** On the held-out 2025 class, adding the four sensor measures slightly reduced WR prediction error but weakened rank ordering. For DBs it modestly improved rank correlation while increasing prediction error.

![Class-specific and pooled Combine-to-game movement associations](outputs/movement_transfer.png)

*Dots show draft-class estimates. Diamonds and bars show class-adjusted pooled estimates and 95% player-bootstrap intervals.*

## How it works

### Movement profiles

![Four-step movement-transfer analysis: Combine tracking, movement profiles, rookie pass plays, and transfer test](assets/movement-method.svg)

The analysis turns 10 Hz tracking into four movement measures: braking, re-acceleration, direction change, and path efficiency. It summarizes player attempts and standardizes results within draft year, position, and drill, so different drills are compared on a common scale without treating them as the same task.

WR profiles use tracked route drills. DB profiles use backpedal and transition, W, and box drills. For game movement, the scanner isolates player tracking from `ball_snap` through `pass_forward`: WRs must have a recorded route, and DBs must have a defensive pass-play coverage assignment. Play measurements are reduced to player-level rookie medians for the transfer analysis.

The archive contains 30,436 qualifying rookie pass plays for 80 WRs and 86 DBs. Players without qualifying tracked pass plays stay in the prospect and outcome tables, but do not enter the movement-transfer correlations.

### Prospect scanner

The Kaggle notebook includes `scan_prospect(query)`. Search with a player's NFL ID or a name fragment to view:

- traditional Combine results and sensor movement measures
- rookie-game movement when qualifying tracking is available
- the three closest earlier-class sensor profiles
- held-out forecast results when available

Historical matches are comparison points for further review, not claims that two players will have the same career.

### Forecast context

The outcome models use traditional Combine measurements, then add four position-specific sensor measures. Models are fit on the 2023 and 2024 classes, with ridge regularization selected on the 2024 class, and evaluated on all 37 WRs and 37 DBs in the held-out 2025 class.

| Position | Model | 2025 MAE | Rank correlation |
|:--|:--|--:|--:|
| WR | Traditional Combine | 0.747 | 0.584 |
| WR | Traditional + sensors | 0.732 | 0.314 |
| DB | Traditional Combine | 0.834 | 0.357 |
| DB | Traditional + sensors | 0.844 | 0.392 |

![Held-out 2025 rookie outcome forecasts](outputs/heldout_scanner_validation.png)

The WR outcome combines rookie route opportunity, target rate, and yards per route. The DB outcome measures rookie defensive role using defensive player-play counts; it is not a coverage-quality grade. Forecast uncertainty bands describe training-sample variation and are not calibrated prediction intervals.

## Run it locally

### Requirements

- Python 3.10 or newer
- The NFL Big Data Bowl 2027 data archive from [Kaggle](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027)

### Setup and run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py /path/to/nfl-big-data-bowl-2027.zip
```

You can also pass an extracted dataset folder instead of a ZIP file. The script reads large game-tracking CSVs in chunks and writes tables and figures to `outputs/` by default. To choose another output folder:

```bash
python analyze.py /path/to/nfl-big-data-bowl-2027.zip --out-dir /path/to/output-folder
```

## Repository map

| File or folder | Purpose |
|:--|:--|
| `docs/` | Responsive, judge-facing static website and interactive prospect lookup |
| `assets/` | Project cover, method graphic, and image credits |
| `scanner_notebook.ipynb` | Self-contained Kaggle notebook with analysis, figures, and `scan_prospect()` lookup |
| `analyze.py` | Local command-line analysis pipeline |
| `writeup_draft.md` | Competition writeup draft |
| `outputs/` | Generated prospect tables, model results, movement-transfer estimates, and figures |
| `requirements.txt` | Python dependencies |

## Reading the results responsibly

The archive has 229 WR/DB Combine prospects across three draft classes and no QB Combine cohort. Only three classes are available, movement-transfer comparisons include players with qualifying rookie tracking, and several factors outside the Combine affect NFL opportunities and movement. The eight position-by-trait transfer comparisons are exploratory and are not adjusted for multiple comparisons.

Use the scanner to generate questions for film review and to organize historical comparisons. Treat the estimates as relative to these cohorts—not as a stand-alone player grade or a guarantee of future performance.

## Image credits

The cover photo is by Aloverit via Wikimedia Commons, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It was resized and combined with project-authored title and tracking overlays. See [`assets/IMAGE_CREDITS.md`](assets/IMAGE_CREDITS.md) for details.

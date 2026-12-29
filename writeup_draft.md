# When Combine Braking Doesn't Carry

## A movement-transfer scanner for wide receivers and defensive backs

### The scouting question

The Combine gives prospects a prescribed movement task. NFL pass plays ask them to move in response to an opponent, route, and ball. Does a player's Combine movement signature carry into that less predictable game setting?

This project builds a scanner that compares a prospect's Combine profile with historical players who moved similarly. Its main analysis tests whether braking, re-acceleration, direction change, and path efficiency from Combine drills show up again in rookie NFL pass-play tracking.

### Data and movement measures

The archive includes 10 Hz Combine and NFL game tracking for the 2023, 2024, and 2025 draft classes. We study 107 WRs and 122 DBs with Combine results. The files contain no QB Combine cohort. Combine position is used for the main split; the player table provides CB, free-safety, and strong-safety labels for descriptive context.

For WRs, the Combine profile uses tracked route drills. For DBs, it uses backpedal/transition, W, and box drills. Each attempt is summarized, then measurements are standardized within draft year, Combine position, and drill name before being combined. This keeps a route drill from being compared directly with a backpedal drill. Speed is smoothed over three frames; braking and re-acceleration use the 10th and 90th percentiles of speed slope over 0.3-second intervals. Direction change is summed only while movement speed is above 0.5. Path efficiency is net displacement divided by path length.

The scan also shows timed Combine results and 40-yard 95th-percentile speed. That speed measure is left out of the sensor model because it closely tracks 40 time in every class (WR r from -0.82 to -0.86; DB r from -0.78 to -0.87). Short-shuttle and 3-cone sensor summaries remain visible, but only 22–39% of each class has those tracked drills, so they are not used in prediction.

### Direct Combine-to-game transfer

We link rookie-season player-play records to game tracking by player, game, and play. For WRs, the tracked window is a route from `ball_snap` through `pass_forward`. For DBs, it is a defensive pass play with a coverage assignment over the same window. Play-level movement is summarized and then reduced to a player median. The analysis includes 30,436 tracked rookie pass plays across 80 WRs and 86 DBs.

Within each draft class, we calculate Spearman rank associations between each Combine movement measure and its rookie-game counterpart. The pooled estimate uses a Fisher-z meta-analysis across classes. Its 95% interval comes from resampling players within each class, preserving the class mix. The eight position-by-trait comparisons are exploratory; intervals are not adjusted for multiple comparisons.

![Class-specific and pooled Combine-to-game movement associations](outputs/movement_transfer.png)

**Figure 1.** Small circles show class-specific estimates. Diamonds and horizontal bars show class-adjusted pooled estimates and 95% player-bootstrap intervals. The DB braking association is negative in all three classes, strongest in 2024, and smaller with wide uncertainty in 2025.

WR movement rankings did not carry into rookie routes: pooled associations ranged from -0.012 to 0.074 across the four traits. The clearest signal was for DB braking. Higher Combine braking rank was associated with lower rookie pass-play braking rank (rho = -0.386, n = 86, 95% interval -0.597 to -0.157). Class-specific estimates were -0.322 in 2023 (n = 27), -0.582 in 2024 (n = 34), and -0.122 in 2025 (n = 25). The 2025 estimate is imprecise, so the pooled pattern is a lead for further study rather than a stable rule.

One explanation is that a pre-set drill and reactive coverage reward different movement choices. The scanner flags a mismatch for film review: a DB who brakes sharply in a prescribed drill may not show the same braking rank during game coverage. It does not label that player as better or worse.

### Does the sensor layer improve forecasts?

For context, we also compare a traditional Combine model with one that adds four position-drill sensor measures. WR outcome combines rookie route opportunity, target rate, and yards per route. DB outcome measures rookie defensive role using defensive player-play counts. Players with no rookie play rows are retained at zero usage. DB role is not a coverage-quality grade.

The models fit on 2023 and 2024, with ridge regularization selected using 2023-to-2024 validation. Both are evaluated on all 37 WRs and 37 DBs from 2025.

| Position | Model | MAE | Rank correlation |
|---|---|---:|---:|
| WR | Traditional | 0.747 | 0.584 |
| WR | Traditional + sensors | 0.732 | 0.314 |
| DB | Traditional | 0.834 | 0.357 |
| DB | Traditional + sensors | 0.844 | 0.392 |

![2025 held-out rookie outcome predictions](outputs/heldout_scanner_validation.png)

**Figure 2.** Each point is one 2025 prospect with observed rookie data. The sensor model slightly reduces WR error but worsens rank ordering; for DBs it improves rank correlation slightly while increasing error. The small cohort does not support a reliable forecast claim.

### How a scout uses the scanner

Search by player name or NFL ID to see traditional results, movement traits, three closest earlier-class Combine profiles, rookie-game movement when available, and model uncertainty. The closest profiles help a scout ask what happened to players with similar movement patterns. Wide bootstrap bands or weak historical matches should lower confidence.

### Limits

Three draft classes provide a small sample. The DB braking result is exploratory, and the class-specific estimates vary in size. Health, scheme, playing time, assignment, and opportunity affect game movement and rookie role. The available DB fields support a role measure more strongly than a direct coverage-quality measure. More classes and additional seasons are needed to determine whether the braking mismatch repeats.

The attached notebook contains the analysis code and emits the scanner tables and figures. The submission uses both Combine and regular-season player tracking, and keeps all model claims tied to the held-out 2025 results.

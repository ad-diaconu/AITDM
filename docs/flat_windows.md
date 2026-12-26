# Windows without gravity in WISDM (E15)

About a fifth of the WISDM windows have **no gravity component**: their mean acceleration is close to 0 instead of
≈ 9.8 m/s². They are most of the LyingDown windows and almost half of the Sitting windows. This page describes them,
fixes the rule that flags them, and says how E16–E18 have to use it ([`BACKLOG.md`](../BACKLOG.md), RQ8). The tables
come from [`data_splitting/audit_flat_windows.py`](../data_splitting/audit_flat_windows.py). The full output, every
table per user, session and fold, is in [`outputs/audits/flat_windows.json`](../outputs/audits/flat_windows.json).
The audit reads the data and trains nothing. It changes neither `data/wisdm/` nor any result.

```bash
python data_splitting/audit_flat_windows.py --transformed <path>/WISDM_at_v2.0_transformed.arff
```

`transformed.arff` is optional. It is in the WISDM archive (`WISDM_at_latest.tar.gz`), but `get_data.py` does not
extract it; the JSON records its sha256. The audit rebuilds the windows from the raw file and checks that they are
identical to `windows.npz` before it uses their segments and timestamps.

## The rule (frozen)

```text
flat  <=>  || mean over the 200 samples of (x, y, z) ||  <  1 m/s²     (raw m/s², before any normalisation)
```

The rule lives in one place, [`data_splitting/flat_windows.py`](../data_splitting/flat_windows.py)
(`flat_mask`, `FLAT_THRESHOLD = 1.0`). It uses numpy only, so every later script can import it. It applies to every
window and every class. It does not look at the label, the user or any model output.

**Why 1 m/s².** The threshold is the lowest point of the label-free histogram of the norm, which has two clear
groups:

| norm of the window mean (m/s²) | 0–0.25 | 0.25–0.5 | 0.5–0.75 | 0.75–1 | 1–1.5 | 1.5–2 | 2–3 | 3–5 | 5–7 | 7–9 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| windows | 5,440 | 206 | 24 | 1 | **0** | 1 | 5 | 118 | 320 | 2,430 | 19,416 |

Between 3 and 7 m/s² there are hundreds of gravity windows, mostly Walking and Jogging: a moving phone does not
average to exactly 9.8. The 3 m/s² cut of the first exploration (E15 plan) therefore caught 6 gravity windows
and made 3 users look mixed. Between 0.75 and 2 m/s² there are only 2 windows. The count barely depends on the
threshold:

| threshold (m/s²) | 0.5 | **1** | 2 | 3 | 5 | 7 |
|---|---|---|---|---|---|---|
| flat windows | 5,646 | **5,671** | 5,672 | 5,677 | 5,795 | 6,115 |
| users with any / only flat windows | 23 / 15 | **23 / 19** | 24 / 19 | 26 / 19 | 36 / 19 | 60 / 21 |

The second definition, the mean of the per-sample norm, never flags a window that this rule calls gravity. The
other way round it misses 725 flat windows, which still contain motion (see below), so the window mean is the
right quantity.

## What they are

| class | flat / all windows | flat / evaluation-grid windows | median max-axis std, flat vs. gravity (m/s²) |
|---|---|---|---|
| Walking | 504 / 12,562 (4 %) | 258 / 6,337 | 1.56 vs. 4.36 |
| Jogging | 113 / 3,610 (3 %) | 60 / 1,831 | 2.14 vs. 8.60 |
| Stairs | 152 / 541 (28 %) | 79 / 282 | 1.58 vs. 3.56 |
| Sitting | 2,641 / 5,843 (45 %) | 1,332 / 2,973 | 0.015 vs. 0.078 |
| Standing | 605 / 2,615 (23 %) | 310 / 1,337 | 0.055 vs. 0.287 |
| LyingDown | 1,656 / 2,790 (59 %) | 832 / 1,408 | 0.0035 vs. 0.043 |
| **all** | **5,671 / 27,961 (20 %)** | **2,871 / 14,168** | |

Training windows overlap (stride 100), so use the evaluation-grid column for counts of distinct data.

- **Whole recordings, never single windows.** Each of the 631 recording segments that yield at least one window
  (user, activity, no gap > 1 s) is
  either all flat (97) or all gravity (534). The same holds for the 274 recording sessions that ignore activity
  changes (a new session after a gap of more than 10 minutes): 47 all flat, 227 all gravity, **0 mixed**.
- **Users.** 23 users have flat windows. 19 of them have nothing else; most are late Actitracker users with ids
  above 1600. Four users switch between kinds of session: 194, 1238, 1319 and 1603. User 1603 has 3,676 windows, of
  which 3,305 are flat, including every LyingDown window (1,477) and 1,753 of 1,929 Sitting windows. Its flat and
  gravity sessions alternate within days (flat 4 June 2013, gravity 20–22 June, flat 26 June–12 July, gravity in
  August and September).
- **A period and a per-recording setting.** Every flat session carries a date between **2013-05-14 and
  2013-07-12** (dates as the phones stored them). Gravity sessions run from 2008 to 2013-09-19; inside the flat
  period there are 477 gravity windows, all from users 194 and 1603. Since 1603 switches within days, this is not
  a simple roll-out of one app version.
- **A different signal path.** On the raw rows, before interpolation, flat sessions have a median absolute value
  of 0.011 m/s² (gravity sessions: 3.9). Their values come on a much finer grid: the median smallest step on x is
  0.001 m/s² per session, against 0.02 in gravity sessions. 71 % of the non-zero raw values in flat sessions are
  exact multiples of 3.0543e-4, against 3.5 % in gravity sessions. That holds for 100 % of the values of users 1117,
  1319, 1638, 1647, 1649, 1679, 1715 and 1724, and 97.5 % of 1603's; users 1696, 1676, 194 and the remaining flat
  users are near 0 %. 3.0543e-4 is 0.0175 °/s in rad/s, the step of common phone gyroscopes. In flat Sitting,
  Standing and LyingDown windows only sensor noise is left. Flat Walking, Jogging and Stairs windows still move, at
  a quarter to a half of the usual spread.

All of this fits a recording setting, used for about two months, that stored a **gravity-free signal** instead of
raw acceleration: linear acceleration, or, for the users on the 3.05e-4 grid, possibly gyroscope rates. For those
users the units of the flat rows are uncertain. It does not fit how anyone moved. Without gravity, the orientation
cue that separates the static postures is gone and only their noise level is left. That is consistent with the
LyingDown → Sitting confusion seen in Stage 1; E16 tests it.

**WISDM's own features show the same effect, from a different version of the data.** In `transformed.arff` (their
10 s features, 5,435 examples) 1,441 examples are flat under the same rule: Standing 419 / 840, LyingDown 387 / 619,
Sitting 299 / 1,410, Walking 205 / 2,185, Jogging 75 / 130 (58 %), Stairs 56 / 251. Of the 15 users flat there, 13 are
flat in our windows too, so the effect is in the published data and not introduced by `prepare_wisdm.py`. But the two
files do not hold the same recordings: 10 of our 23 flat users are not in the arff at all, per-user counts differ
widely (1603: 637 examples there, 1,848 evaluation windows here; 1696: 14 vs. 371), user 1238 is all flat there
(264 / 264) but mixed here (161 / 294), and users 1707 (111 / 111 flat there, 0 / 59 here) and 1104 (108 / 218 there,
0 / 100 here) have gravity in every raw row. This is noted here, not resolved.

## Where they sit in our folds

The validation and test sets use the evaluation grid. The table gives flat windows per set, with LyingDown and Sitting
separately (flat / all), and the users they come from.

| fold | validation: flat / all | val LyingDown | val Sitting | test: flat / all | test LyingDown | test Sitting |
|---|---|---|---|---|---|---|
| 0 | 738 / 2,128 (35 %; 1696, 1117, 1320, 1319, ...) | 64 / 131 | 333 / 406 | 1,695 / 3,697 (1603: 1,658) | 739 / 752 | 879 / 1,034 |
| 1 | 1,768 / 3,295 (1603: 1,658) | 739 / 744 | 896 / 1,019 | 544 / 2,621 | 32 / 145 | 260 / 473 |
| 2 | 1,777 / 3,371 (1603) | 756 / 769 | 890 / 1,050 | 154 / 2,599 | 35 / 156 | 45 / 489 |
| 3 | 1,806 / 3,345 (1603) | 752 / 752 | 915 / 1,051 | 160 / 2,619 | 13 / 146 | 92 / 481 |
| 4 | 1,758 / 3,370 (1603) | 756 / 788 | 890 / 1,051 | 318 / 2,632 | 13 / 209 | 56 / 496 |

Pooled over the five test sets (each user is a test user exactly once): LyingDown 832 / 1,408 flat (59 %), Sitting
1,332 / 2,973 (45 %), Standing 310 / 1,337, Stairs 79 / 282.

User 1603 is a test user in fold 0 and a **validation** user in folds 1–4. There, 96–100 % of the validation
LyingDown windows are flat. So every model in those folds was selected (best epoch or round) partly on how it handles
1603's flat windows, which affects every reported number, Stage 2 included. Paired comparisons are made on the same
windows, but methods may handle flat windows differently (FedBN's local BatchNorm, for example): whether a
method's gain comes from the flat windows is what E16 checks.

## What E16–E18 must do with this

- **E16 (re-score saved models).** Use `flat_mask` on the raw test windows: the partitions keep `x` un-normalised
  (`split_data.py`), so it works on `test.npz` directly. Pool the test windows over the five folds rather than
  reporting per fold. Report per-class F1 on flat and on gravity windows, and keep Walking, Jogging and Stairs flat
  windows separate from the static ones. The placebo removes, within every (fold, class), as many windows as are
  flat, drawn at random from all its windows (not only gravity ones: in fold 0, 739 of the 752 LyingDown test
  windows are flat; and not across folds, which would compare different models). The script is
  [`explainability/flat_window_scores.py`](../explainability/flat_window_scores.py) (B7).
- **E17 (probe).** The observed flat windows look like the synthetic input: static windows have a median
  within-window std of 0.003–0.06 m/s² around 0, and dynamic ones keep their motion without the offset. Caveat: for
  the users on the 3.05e-4 grid the flat rows may be gyroscope rates, so their scale is not necessarily m/s².
- **E18 (retrain without flat windows).** "The same folds" is not possible as stated. Without flat windows, fold 3's
  validation set has **no** LyingDown window and fold 0's validation set has **no** Stairs window. That breaks the
  rule `prepare_wisdm.py` enforces when it builds folds (every class in every train / validation / test set), and
  other cells become nearly empty: 5 LyingDown windows in fold 1's validation set, 13 in fold 2's, 13 in fold 0's
  test set, 11 Stairs windows in fold 4's test set. E18 needs new folds, or a documented exception. It must also report
  its models on the original, unfiltered test windows next to the filtered ones; otherwise the benchmark changes
  along with the training data.
- **B7 (tooling).** Computing the mask on the fly from raw `x` with `flat_mask` is enough. Storing a flag in
  `windows.npz` would change the data file and its cluster copy without adding information.

## E16: LyingDown with and without flat windows

The Stage 1 weights were not kept, so the centralised FCN and S2 K = 5 FedAvg / FedBN were retrained with the
Stage 1 settings ([`outputs/wisdm_e16`](../outputs/wisdm_e16), [`outputs/wisdm_fl_e16`](../outputs/wisdm_fl_e16);
centralised and personalised FedBN reproduce Stage 1 within ±0.01, FedAvg and global BN +0.009, n.s.,
[`reproduction.json`](../outputs/wisdm_fl_e16/reproduction.json)). They were re-scored with
[`flat_window_scores.py`](../explainability/flat_window_scores.py) on the pooled test users
([`outputs/flat_windows/e16_s2_K5.json`](../outputs/flat_windows/e16_s2_K5.json)). The decision rule was fixed
before the re-scoring: LyingDown recall without flat windows must exceed the 97.5th percentile of a fold-stratified
placebo in all 3 seeds and flat-LyingDown users must score below gravity-LyingDown users ("effect"); with a recall
of at least 0.5 the effect is "confirmed", below it "partly", without it "refuted".

| model | LyingDown recall: all windows | gravity only (seeds 1 / 2 / 3) | placebo | users: flat vs gravity | rule |
|---|---|---|---|---|---|
| centralised FCN | 0.058 | 0.141 (0.134 / 0.090 / 0.200) | 0.118 | 0.00 vs 0.24 | partly |
| FedAvg | 0.049 | 0.112 (0.089 / 0.109 / 0.137) | 0.097 | 0.04 vs 0.23 | refuted |
| FedBN, global BN | 0.048 | 0.111 (0.113 / 0.118 / 0.101) | 0.097 | 0.04 vs 0.24 | refuted |

- **Flat windows are not the main reason LyingDown fails (RQ8: no).** Without them LyingDown recall stays at most
  0.200 in any seed, and 68–86 % of the LyingDown windows *with* gravity are predicted as Sitting.
- **Most of the rise is which users are left.** About three quarters of the step from all windows to gravity
  windows (centralised 0.060 of 0.083, FedAvg 0.048 of 0.063, FedBN 0.049 of 0.063) is fold 0's user 1603, whom every
  model misses; the within-fold comparison rests on 93 flat LyingDown windows of 7 users in folds 1–4.
- **Flat LyingDown is almost never recognised,** but neither is the typical gravity user: the user means
  (0.00–0.04 vs 0.23–0.24) hide a median gravity user of 0.00–0.04. Users 602, 726 and 1775 hold 43 % of the gravity
  LyingDown windows and score 0–0.10.
- **Flat static windows are mapped as one block.** In every centralised run they go to Sitting (98–100 %); in 7 of
  30 federated runs the selected model sends all of them to Walking (5 fold-1 runs) or to LyingDown (both fold-4
  seed-3 runs, which cause the two refutations). Validation macro-F1 does not penalise this, because folds 1–4
  validate on user 1603's flat windows. Flat Standing is never recognised (F1 without flat windows 0.79–0.80 vs 0.72
  for the placebo).
- Limits: the placebo treats windows as independent, so its band is too narrow; the conclusions are about the
  retrained models; personalised FedBN cannot be re-scored (its local BatchNorm is not saved).

For E18 this leaves the selection confound, not LyingDown, as the reason to retrain: the selected round decides
where flat input goes.

The cut was chosen from the histogram alone, before any model was re-scored. Do not change it after looking at model
results.

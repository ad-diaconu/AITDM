"""E15: audit of the WISDM windows without gravity ("flat" windows). Read-only: trains nothing, changes no data.

    python data_splitting/audit_flat_windows.py \
        --input data/raw/wisdm/WISDM_at_v2.0_raw.txt --windows data/wisdm \
        [--transformed path/to/WISDM_at_v2.0_transformed.arff] --out outputs/audits/flat_windows.json

The rule is data_splitting/flat_windows.py (||window mean|| < FLAT_THRESHOLD m/s^2). The audit
1. checks the threshold on the label-free histogram of that norm (and against the mean of the per-sample norm),
2. counts flat windows per class, user, recording segment, recording session (gap > --session-gap-min, ignoring
   activity changes) and fold x split, on all windows and on the non-overlapping evaluation grid,
3. compares the raw rows of flat and gravity sessions (value resolution, exact zeros, spread),
4. optionally compares with WISDM's own 10 s features (transformed.arff, XAVG / YAVG / ZAVG).
It rebuilds the windows from the raw file with prepare_wisdm.py and asserts they equal windows.npz.
Findings: docs/flat_windows.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from flat_windows import FLAT_THRESHOLD, flat_mask, gravity_norm
from prepare_wisdm import CLASSES, load_and_clean, make_windows

SWEEP = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0]
# the step of many flat sessions' raw values: 0.0175 deg/s in rad/s, a common phone gyroscope resolution
QUANTUM = 3.0543262e-4


def on_grid(v: np.ndarray, q: float = QUANTUM) -> np.ndarray:
    """True for non-zero values that are integer multiples of q (to float32 precision)."""
    k = np.round(v / q)
    return (k != 0) & (np.abs(v - k * q) <= 1e-6 * np.maximum(np.abs(v), q))


def by_class(mask: np.ndarray, y: np.ndarray) -> dict:
    return {c: [int((mask & (y == i)).sum()), int((y == i).sum())] for i, c in enumerate(CLASSES)}


def resolution(v: np.ndarray) -> float:
    """Smallest positive step between the distinct values of one axis (the sensor's quantum, roughly)."""
    u = np.unique(v)
    d = np.diff(u)
    d = d[d > 0]
    return float(d.min()) if len(d) else float("nan")


def threshold_check(g: np.ndarray, mon: np.ndarray, y: np.ndarray, users: np.ndarray, ev: np.ndarray) -> dict:
    edges = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1e9]
    hist = np.histogram(g, bins=edges)[0]
    sweep = {}
    for t in SWEEP:
        f = g < t
        per_user = Counter(users[f])
        totals = Counter(users)
        sweep[str(t)] = {
            "flat_windows": int(f.sum()), "flat_eval_windows": int((f & ev).sum()),
            "per_class": by_class(f, y),
            "users_any_flat": len(per_user),
            "users_all_flat": sum(per_user[u] == totals[u] for u in per_user),
            "users_mixed": sum(per_user[u] < totals[u] for u in per_user),
        }
    f, m = g < FLAT_THRESHOLD, mon < FLAT_THRESHOLD
    return {
        "histogram_edges": edges[:-1] + ["inf"], "histogram_counts": hist.tolist(),
        "sweep": sweep,
        "agreement_with_mean_of_norm": {"both_flat": int((f & m).sum()), "only_mean_norm": int((f & ~m).sum()),
                                        "only_mean_of_norm": int((~f & m).sum()), "neither": int((~f & ~m).sum())},
        "near_threshold": {"windows_0.5_to_2": int(((g >= 0.5) & (g < 2)).sum()),
                           "their_mean_of_norm": np.round(np.sort(mon[(g >= 0.5) & (g < 2)]), 2).tolist()},
    }


def sessions(df: pd.DataFrame, gap_min: float) -> np.ndarray:
    """Session id per row: a new session at a user change or a gap > gap_min minutes (activity ignored)."""
    dt = df.ts.diff()
    new = (df.user != df.user.shift()) | (dt > gap_min * 60_000) | dt.isna()
    return new.cumsum().to_numpy()


def main() -> None:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", type=Path, default=Path("data/raw/wisdm/WISDM_at_v2.0_raw.txt"))
    p.add_argument("--windows", type=Path, default=Path("data/wisdm"))
    p.add_argument("--transformed", type=Path, default=None, help="WISDM_at_v2.0_transformed.arff (optional)")
    p.add_argument("--session-gap-min", type=float, default=10.0)
    p.add_argument("--out", type=Path, default=Path("outputs/audits/flat_windows.json"))
    args = p.parse_args()

    meta = json.loads((args.windows / "meta.json").read_text())
    d = np.load(args.windows / "windows.npz")
    x, y, users, ev = d["x"], d["y"], d["user"], d["is_eval"]
    g = gravity_norm(x)
    mon = np.linalg.norm(x, axis=2).mean(1)
    flat = flat_mask(x)
    out = {"rule": f"||mean over the window of (x, y, z)|| < {FLAT_THRESHOLD} m/s^2 (data_splitting/flat_windows.py)",
           "threshold": FLAT_THRESHOLD, "n_windows": int(len(y)), "n_eval_windows": int(ev.sum()),
           "flat_windows": int(flat.sum()), "flat_eval_windows": int((flat & ev).sum()),
           "per_class": by_class(flat, y), "per_class_eval": by_class(flat[ev], y[ev]),
           "threshold_check": threshold_check(g, mon, y, users, ev)}

    # signal inside the windows: static = noise only? dynamic = motion without gravity?
    sd = x.std(1).max(1)
    out["max_axis_std_median"] = {c: {"flat": float(np.median(sd[flat & (y == i)])) if (flat & (y == i)).any() else None,
                                      "gravity": float(np.median(sd[~flat & (y == i)]))}
                                  for i, c in enumerate(CLASSES)}

    # rebuild the windows from the raw file, with their segment and start time
    df, _ = load_and_clean(args.input)
    p_ = meta["params"]
    x2, y2, u2, e2, seg, t0 = make_windows(df, p_["window"], p_["train_stride"], p_["eval_stride"],
                                          p_["max_gap_ms"], return_info=True)
    assert np.array_equal(x2, x) and np.array_equal(y2, y) and np.array_equal(u2, users) and np.array_equal(e2, ev), \
        "windows rebuilt from the raw file differ from windows.npz"
    del x2
    df = df.reset_index(drop=True)
    sess_row = sessions(df, args.session_gap_min)
    key_rows = df.user.to_numpy(np.int64) * 10**13 + df.ts.to_numpy(np.int64)
    row_of_win = np.searchsorted(key_rows, users * 10**13 + t0, side="right") - 1
    assert (df.user.to_numpy()[row_of_win] == users).all()
    sess = sess_row[row_of_win]

    def purity(ids: np.ndarray) -> dict:
        frac = pd.Series(flat).groupby(ids).mean()
        size = pd.Series(flat).groupby(ids).size()
        mixed = (frac > 0) & (frac < 1)
        return {"groups": int(len(frac)), "all_flat": int((frac == 1).sum()), "no_flat": int((frac == 0).sum()),
                "mixed": int(mixed.sum()), "windows_in_mixed_groups": int(size[mixed].sum()),
                "flat_windows_in_mixed_groups": int(pd.Series(flat).groupby(ids).sum()[mixed].sum())}

    out["segments"] = purity(seg)
    out["sessions"] = {"gap_minutes": args.session_gap_min, **purity(sess)}

    # per user, with the sessions of the users that have both kinds of windows
    t_day = pd.to_datetime(t0, unit="ms", utc=True).strftime("%Y-%m-%d").to_numpy()
    users_out = {}
    for u in np.unique(users[flat]):
        m = users == u
        entry = {"windows": int(m.sum()), "flat": int((flat & m).sum()), "per_class": by_class(flat[m], y[m]),
                 "first_day": str(t_day[m].min()), "last_day": str(t_day[m].max())}
        entry["category"] = "all-flat" if entry["flat"] == entry["windows"] else "mixed"
        if entry["category"] == "mixed":
            rows = []
            for s in np.unique(sess[m]):
                ms = m & (sess == s)
                rows.append({"session": int(s), "first_day": str(t_day[ms].min()), "last_day": str(t_day[ms].max()),
                             "windows": int(ms.sum()), "flat": int((flat & ms).sum()),
                             "classes": sorted({CLASSES[i] for i in y[ms]})})
            entry["sessions"] = rows
        users_out[str(int(u))] = entry
    out["users"] = users_out
    gravity_days = t_day[~flat]
    out["days"] = {"flat": [str(t_day[flat].min()), str(t_day[flat].max())],
                   "gravity": [str(gravity_days.min()), str(gravity_days.max())]}
    inside = ~flat & (t_day >= t_day[flat].min()) & (t_day <= t_day[flat].max())
    out["days"]["gravity_windows_inside_flat_period"] = {
        "windows": int(inside.sum()), "users": {str(int(u)): int(n) for u, n in Counter(users[inside]).most_common()}}

    # raw rows (before interpolation): sessions whose windows are all flat vs. all with gravity
    frac = pd.Series(flat).groupby(sess).mean()
    kind_of_sess = {s: ("flat" if f == 1 else "gravity" if f == 0 else "mixed") for s, f in frac.items()}
    kind_row = np.array([kind_of_sess.get(s, "no window") for s in sess_row])
    raw = {}
    for kind in ("flat", "gravity"):
        sel = kind_row == kind
        xyz = df.loc[sel, ["x", "y", "z"]].to_numpy()
        res = [resolution(df.loc[sel & (sess_row == s), "x"].to_numpy())
               for s in np.unique(sess_row[sel])]
        raw[kind] = {"rows": int(sel.sum()), "sessions": len(res),
                     "exact_zero_fraction": float((xyz == 0).mean()),
                     "abs_value_median": float(np.median(np.abs(xyz))),
                     "row_norm_pct_5_50_95": np.percentile(np.linalg.norm(xyz, axis=1), [5, 50, 95]).round(3).tolist(),
                     "x_resolution_per_session_pct_10_50_90": np.nanpercentile(res, [10, 50, 90]).tolist()}
        nz = xyz[xyz != 0]
        raw[kind]["nonzero_values_on_quantum_grid"] = float(on_grid(nz).mean())
    flat_rows = df.loc[kind_row == "flat"]
    raw["quantum"] = QUANTUM
    raw["flat_on_grid_per_user"] = {
        str(int(u)): round(float(on_grid(v[v != 0]).mean()), 3)
        for u, g_ in flat_rows.groupby("user") for v in [g_[["x", "y", "z"]].to_numpy().ravel()]}
    out["raw_rows"] = raw

    # folds: flat windows per split and class, the users they come from, and what is left without them
    folds = []
    for k in range(len(meta["folds"])):
        fk = {}
        for split in ("train", "val", "test"):
            idx = d[f"{split}{k}"]
            fu = Counter(users[idx][flat[idx]])
            fk[split] = {"windows": int(len(idx)), "flat": int(flat[idx].sum()),
                         "per_class": by_class(flat[idx], y[idx]),
                         "gravity_per_class": {c: int((~flat[idx] & (y[idx] == i)).sum()) for i, c in enumerate(CLASSES)},
                         "flat_users": {str(int(u)): int(n) for u, n in fu.most_common()}}
        folds.append(fk)
    out["folds"] = folds
    test_all = np.concatenate([d[f"test{k}"] for k in range(len(meta["folds"]))])
    out["test_pooled"] = {"windows": int(len(test_all)), "per_class": by_class(flat[test_all], y[test_all])}

    # WISDM's own features
    if args.transformed:
        blob = args.transformed.read_bytes()
        rows = [ln.split(",") for ln in blob.decode().splitlines()
                if ln.strip() and not ln.lstrip().startswith(("@", "%"))]
        tu = np.array([int(r[0]) for r in rows])
        tc = np.array([r[-1].strip() for r in rows])
        tavg = np.array([[float(v) for v in r[-14:-11]] for r in rows])  # XAVG, YAVG, ZAVG
        tf = np.linalg.norm(tavg, axis=1) < FLAT_THRESHOLD
        ours = Counter(users[flat & ev])
        theirs = Counter(tu[tf])
        out["transformed"] = {
            "file": args.transformed.name, "sha256": hashlib.sha256(blob).hexdigest(),
            "source": "WISDM_at_latest.tar.gz from https://www.cis.fordham.edu/wisdm/includes/datasets/latest/",
            "examples": int(len(tu)), "flat": int(tf.sum()),
            "per_class": {c: [int((tf & (tc == c)).sum()), int((tc == c).sum())] for c in CLASSES},
            "users_flat_theirs": len(theirs), "users_flat_ours_eval": len(ours),
            "users_flat_in_both": len(set(theirs) & set(ours)),
            "per_user": {str(int(u)): {"theirs": [int(theirs.get(u, 0)), int((tu == u).sum())],
                                       "ours_eval": [int(ours.get(u, 0)), int(((users == u) & ev).sum())]}
                         for u in sorted(set(theirs) | set(ours))},
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    t = out["threshold_check"]
    print(f"flat windows: {out['flat_windows']} of {out['n_windows']} ({out['flat_eval_windows']} of "
          f"{out['n_eval_windows']} on the evaluation grid)")
    print("histogram of ||mean||:", dict(zip(map(str, t["histogram_edges"]), t["histogram_counts"])))
    print("segments:", out["segments"])
    print("sessions:", out["sessions"])
    print("raw rows:", json.dumps(out["raw_rows"]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

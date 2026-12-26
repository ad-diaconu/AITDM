"""Re-score saved WISDM models on windows with and without gravity, with a placebo control (B7, for E16).

E15 found that about a fifth of the windows were recorded without gravity ("flat": the norm of the raw window mean
is below 1 m/s^2, data_splitting/flat_windows.py). This script asks how much of a model's score, per class, comes
from those windows. It trains nothing: it loads the saved weights of finished runs and predicts their test (or
validation) windows again.

    # one or more method folders (each holds fold<k>/seed<s>/ runs) or single run folders
    python explainability/flat_window_scores.py outputs/wisdm/fcn outputs/wisdm_fl/s2_K5/fcn-fedavg \
        outputs/wisdm_fl/s2_K5/fcn-fedbn --out outputs/flat_windows/stage1_s2_K5.json

For every method and seed, the windows of all its folds are pooled (each user is a test user exactly once), then
scored three ways:

* all       every window: must reproduce the run's own numbers (checked per run, see "check" in the JSON)
* gravity   the flat windows removed
* flat      only the flat windows

Placebo: removing windows changes per-class F1 by itself (support and the other classes' precision change). So, for
each class c, the same number of windows as it has flat ones is removed at random from ALL windows of class c, many
times (--draws). The "gravity" score is compared with that distribution: if flat windows were no harder than any
others of their class, it would sit inside it. (Drawing only from gravity windows, as first planned, is not possible:
in fold 0, 739 of the 752 LyingDown test windows are flat.)

Which weights are scored: model.pt (centralised) or final_model.pt (federated: the global model at the selected
round). For FedBN that is the model with averaged BatchNorm at the PERSONALISED best round, so it reproduces
history["gtest_f1"] of that round, not result["global_bn"]["test"] (selected at its own round).

Weights are not in git: run this where the runs were trained (fep), or copy the run folders with their weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fl_app"))
sys.path.insert(0, str(REPO))
from aitdm_fl.task import CLASSES, build_model, get_device, load_state, predict, scores  # noqa: E402

from data_splitting.flat_windows import FLAT_THRESHOLD, flat_mask  # noqa: E402

K = len(CLASSES)
CHECK_TOL = 1e-3  # |re-scored - stored| macro-F1; above it the run is flagged (GPU vs CPU can differ slightly)


# ------------------------------------------------------------------ pure helpers (tested)
def confusions(y: np.ndarray, pred: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Confusion matrices of the windows selected by each row of keep: (D, N) bool -> (D, K, K)."""
    idx = (y * K + pred)[None, :]
    rows = np.where(keep, idx, K * K)  # dropped windows go to an overflow bin
    out = np.stack([np.bincount(r, minlength=K * K + 1)[:K * K] for r in rows])
    return out.reshape(-1, K, K)


def f1_per_class(cm: np.ndarray) -> np.ndarray:
    """(..., K, K) -> (..., K) per-class F1, 0 where undefined (as task.scores)."""
    cm = cm.astype(float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted = cm.sum(-1), cm.sum(-2)
    denom = support + predicted
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(cm: np.ndarray) -> np.ndarray:
    """(..., K, K) -> (...) macro-F1 over the classes present (as task.scores)."""
    present = cm.sum(-1) > 0
    f1 = f1_per_class(cm)
    return np.where(present.any(-1), (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1), 0.0)


def placebo_masks(y: np.ndarray, flat: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(draws, N) bool keep-masks: per class, as many windows as it has flat ones removed at random from all of
    the class's windows."""
    keep = np.ones((draws, len(y)), bool)
    for c in range(K):
        members = np.flatnonzero(y == c)
        n_drop = int(flat[members].sum())
        if n_drop == 0:
            continue
        # argsort of uniform noise = an independent random permutation per draw
        order = np.argsort(rng.random((draws, len(members))), axis=1)[:, :n_drop]
        keep[np.arange(draws)[:, None], members[order]] = False
    return keep


# ------------------------------------------------------------------ runs
def find_runs(paths: list[Path]) -> dict[str, list[Path]]:
    """{method name: run folders}: a path is a run (has results.json) or a folder of fold<k>/seed<s>/ runs."""
    groups: dict[str, list[Path]] = {}
    for p in paths:
        runs = [p] if (p / "results.json").exists() else sorted(r.parent for r in p.glob("fold*/seed*/results.json"))
        if not runs:
            raise SystemExit(f"no results.json in {p} or {p}/fold*/seed*/")
        parts = p.resolve().parts  # <...>/<split>/<method>[/fold<k>/seed<s>]
        name = "/".join(parts[-4:-2] if runs == [p] else parts[-2:])
        groups.setdefault(name, []).extend(runs)
    return groups


def load_windows(result: dict, data: str, windows: Path, partitions_root: Path):
    """(raw x, y, normalisation mean, std) of a run's test or validation windows."""
    k = result["fold"]
    if "split" in result:  # federated: the fold's partition folder
        pdir = partitions_root / f"{result['split']}_K{result['num_clients']}" / f"fold{k}"
        norm = json.loads((pdir / "meta.json").read_text())["normalisation"]
        if data == "test":
            d = np.load(pdir / "test.npz")
            x, y = d["x_test"], d["y_test"]
        else:
            files = sorted(pdir.glob("client_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
            parts = [np.load(f) for f in files]
            x = np.concatenate([p["x_val"] for p in parts])
            y = np.concatenate([p["y_val"] for p in parts])
    else:  # centralised: windows.npz and the normalisation the run used
        d = np.load(windows)
        idx = d[f"{data}{k}"]
        x, y, norm = d["x"][idx], d["y"][idx], result["normalisation"]
    return x, y.astype(np.int64), np.asarray(norm["mean"], np.float32), np.asarray(norm["std"], np.float32)


def stored_f1(result: dict, data: str) -> tuple[float, str]:
    """The run's own macro-F1 of the model whose weights are saved, and where it was read from."""
    if "split" not in result:
        return result[data]["f1_macro"], f"{data}.f1_macro"
    key = ("g" if "global_bn" in result else "") + f"{data}_f1"
    return result["history"][result["best_round"] - 1][key], f"history[best_round].{key}"


def score_run(run: Path, data: str, windows: Path, partitions_root: Path, device) -> dict:
    result = json.loads((run / "results.json").read_text())
    weights = run / "final_model.pt" if (run / "final_model.pt").exists() else run / "model.pt"
    if not weights.exists():
        raise SystemExit(f"no final_model.pt / model.pt in {run}: weights are not in git, run this where the run "
                         "was trained (fep) or copy the run folder with its weights")
    x, y, mean, std = load_windows(result, data, windows, partitions_root)
    model = build_model(result["model"])
    load_state(model, torch.load(weights, map_location="cpu"))
    _, pred = predict(model, ((x - mean) / std).astype(np.float32), device)
    stored, source = stored_f1(result, data)
    rescored = scores(np.bincount(y * K + pred, minlength=K * K))["f1_macro"]
    return {"run": run, "fold": result["fold"], "seed": result["seed"], "y": y, "pred": pred, "flat": flat_mask(x),
            "check": {"stored": stored, "source": source, "rescored": rescored, "ok": abs(stored - rescored) <= CHECK_TOL}}


# ------------------------------------------------------------------ summary
def summarise_seed(runs: list[dict], draws: int, rng: np.random.Generator) -> dict:
    """Pool the folds of one seed and score all / gravity / flat windows and the placebo."""
    y = np.concatenate([r["y"] for r in runs])
    pred = np.concatenate([r["pred"] for r in runs])
    flat = np.concatenate([r["flat"] for r in runs])
    cm_all, cm_grav, cm_flat = confusions(y, pred, np.stack([np.ones_like(flat), ~flat, flat]))
    cm_plac = confusions(y, pred, placebo_masks(y, flat, draws, rng))
    f1_plac, mf1_plac = f1_per_class(cm_plac), macro_f1(cm_plac)
    f1_grav = f1_per_class(cm_grav)

    def subset(cm):
        s = scores(cm)
        return {"f1_macro": s["f1_macro"], "accuracy": s["accuracy"],
                "per_class": {c: {m: s["per_class"][c][m] for m in ("f1", "recall", "precision", "support")}
                              for c in CLASSES},
                "confusion_matrix": s["confusion_matrix"]}

    def placebo(values, observed):
        return {"mean": float(values.mean()), "p2.5": float(np.percentile(values, 2.5)),
                "p97.5": float(np.percentile(values, 97.5)),
                "share_at_least_gravity": float(np.mean(values >= observed))}

    return {"folds": sorted(r["fold"] for r in runs), "windows": int(len(y)), "flat_windows": int(flat.sum()),
            "all": subset(cm_all), "gravity": subset(cm_grav), "flat": subset(cm_flat),
            "placebo": {"draws": draws, "f1_macro": placebo(mf1_plac, macro_f1(cm_grav)),
                        "per_class_f1": {c: placebo(f1_plac[:, i], f1_grav[i]) for i, c in enumerate(CLASSES)}}}


def mean_over_seeds(per_seed: dict) -> dict:
    seeds = list(per_seed.values())
    out = {}
    for sub in ("all", "gravity", "flat"):
        out[sub] = {"f1_macro": float(np.mean([s[sub]["f1_macro"] for s in seeds])),
                    "f1_macro_std": float(np.std([s[sub]["f1_macro"] for s in seeds], ddof=1)) if len(seeds) > 1
                    else 0.0,
                    "per_class_f1": {c: float(np.mean([s[sub]["per_class"][c]["f1"] for s in seeds])) for c in CLASSES}}
    out["placebo_f1_macro"] = float(np.mean([s["placebo"]["f1_macro"]["mean"] for s in seeds]))
    out["placebo_per_class_f1"] = {c: float(np.mean([s["placebo"]["per_class_f1"][c]["mean"] for s in seeds]))
                                   for c in CLASSES}
    return out


def print_method(name: str, summary: dict, checks: list[dict]) -> None:
    bad = [c for c in checks if not c["ok"]]
    print(f"\n{name}: {len(checks)} runs, check {'OK' if not bad else f'{len(bad)} OFF'} "
          f"(max |re-scored - stored| {max(abs(c['rescored'] - c['stored']) for c in checks):.1e})")
    print(f"  {'':<10} {'all':>6} {'gravity':>8} {'placebo':>8} {'flat':>6}")
    rows = [("macro-F1", summary[s]["f1_macro"] if s != "placebo" else summary["placebo_f1_macro"])
            for s in ("all", "gravity", "placebo", "flat")]
    print(f"  {'macro-F1':<10} " + " ".join(f"{v:>{w}.3f}" for (_, v), w in zip(rows, (6, 8, 8, 6))))
    for c in CLASSES:
        vals = (summary["all"]["per_class_f1"][c], summary["gravity"]["per_class_f1"][c],
                summary["placebo_per_class_f1"][c], summary["flat"]["per_class_f1"][c])
        print(f"  {c:<10} " + " ".join(f"{v:>{w}.3f}" for v, w in zip(vals, (6, 8, 8, 6))))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("paths", type=Path, nargs="+", help="method folders (fold<k>/seed<s>/ inside) or run folders")
    p.add_argument("--data", choices=["test", "val"], default="test")
    p.add_argument("--draws", type=int, default=1000, help="placebo draws per seed")
    p.add_argument("--placebo-seed", type=int, default=0)
    p.add_argument("--windows", type=Path, default=REPO / "data/wisdm/windows.npz", help="for centralised runs")
    p.add_argument("--partitions-root", type=Path, default=REPO / "data/partitions/wisdm", help="for federated runs")
    p.add_argument("--out", type=Path, required=True, help="JSON with every number")
    p.add_argument("--allow-mismatch", action="store_true", help="write the JSON even if a run's check fails")
    args = p.parse_args()
    if args.data == "test":
        print("NOTE: scoring the TEST users of models already chosen (E16's final numbers).")

    device = get_device()
    rng = np.random.default_rng(args.placebo_seed)
    report = {"data": args.data, "flat_threshold": FLAT_THRESHOLD, "placebo_seed": args.placebo_seed, "methods": {}}
    failed = False
    for name, run_dirs in find_runs(args.paths).items():
        runs = [score_run(r, args.data, args.windows, args.partitions_root, device) for r in run_dirs]
        by_seed = defaultdict(list)
        for r in runs:
            by_seed[r["seed"]].append(r)
        folds = {s: sorted(r["fold"] for r in rs) for s, rs in by_seed.items()}
        if len({tuple(f) for f in folds.values()}) > 1 or any(len(f) != len(set(f)) for f in folds.values()):
            print(f"WARNING {name}: seeds cover different folds {folds}: pooled scores are not comparable")
        per_seed = {int(s): summarise_seed(rs, args.draws, rng) for s, rs in sorted(by_seed.items())}
        checks = [{"run": str(r["run"]), **r["check"]} for r in runs]
        summary = mean_over_seeds(per_seed)
        report["methods"][name] = {"runs": len(runs), "checks": checks, "summary": summary, "per_seed": per_seed,
                                   "per_run": [{"run": str(r["run"]), "fold": r["fold"], "seed": r["seed"],
                                                "windows": int(len(r["y"])), "flat_windows": int(r["flat"].sum()),
                                                **{k: float(macro_f1(cm)) for k, cm in zip(
                                                    ("all", "gravity", "flat"),
                                                    confusions(r["y"], r["pred"],
                                                               np.stack([np.ones_like(r["flat"]), ~r["flat"],
                                                                         r["flat"]])))}}
                                               for r in runs]}
        print_method(name, summary, checks)
        failed |= any(not c["ok"] for c in checks)

    if failed and not args.allow_mismatch:
        raise SystemExit("\nre-scored macro-F1 differs from a run's stored number by more than "
                         f"{CHECK_TOL}: wrong weights, data or normalisation? (--allow-mismatch to write anyway)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

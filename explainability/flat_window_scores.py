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

Placebo: removing windows changes per-class scores by itself (support and the other classes' precision change).
So, within every (fold, class) stratum, as many windows as it has flat ones are removed at random from ALL its
windows, many times (--draws). The "gravity" score is compared with that distribution: if flat windows were no
harder than other windows of their class in the same fold (same model), it would sit inside it. Stratifying by fold
matters: flatness is a per-user property, and most flat LyingDown windows are one user in fold 0, so a placebo that
draws across folds would compare different models. "placebo_class" (per class only, across folds) is kept as a
secondary view. Drawing only from gravity windows is not possible: in fold 0, 739 of the 752 LyingDown test windows
are flat. Windows of one user are not independent, so the placebo band is narrower than the real uncertainty: the
per-user view ("per_user": recall per user and class, mean over seeds) is the check on that.

Which weights are scored: model.pt (centralised) or final_model.pt (federated: the global model at the selected
round). For FedBN runs that saved final_model_global_bn.pt (E16 onwards), that file is scored instead: the
averaged-BatchNorm model at its own best round, the model result["global_bn"] reports. Older FedBN runs only have
final_model.pt, the averaged-BN model at the PERSONALISED best round, which reproduces history["gtest_f1"] of that
round instead (the check records which).

Weights are not in git: run this where the runs were trained (fep), or copy the run folders with their weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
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


def recall_precision(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., K, K) -> per-class recall and precision, (..., K) each, 0 where undefined (as task.scores)."""
    cm = cm.astype(float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted = cm.sum(-1), cm.sum(-2)
    return (np.divide(tp, support, out=np.zeros_like(tp), where=support > 0),
            np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0))


def macro_f1(cm: np.ndarray) -> np.ndarray:
    """(..., K, K) -> (...) macro-F1 over the classes present (as task.scores)."""
    present = cm.sum(-1) > 0
    f1 = f1_per_class(cm)
    return np.where(present.any(-1), (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1), 0.0)


def placebo_masks(strata: np.ndarray, flat: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(draws, N) bool keep-masks: in every stratum (e.g. fold * K + class), as many windows as it has flat ones
    removed at random from all of the stratum's windows."""
    keep = np.ones((draws, len(strata)), bool)
    for c in np.unique(strata):
        members = np.flatnonzero(strata == c)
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
    """(raw x, y, user, normalisation mean, std) of a run's test or validation windows."""
    k = result["fold"]
    if "split" in result:  # federated: the fold's partition folder
        pdir = partitions_root / f"{result['split']}_K{result['num_clients']}" / f"fold{k}"
        norm = json.loads((pdir / "meta.json").read_text())["normalisation"]
        if data == "test":
            d = np.load(pdir / "test.npz")
            x, y, u = d["x_test"], d["y_test"], d["u_test"]
        else:
            files = sorted(pdir.glob("client_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
            parts = [np.load(f) for f in files]
            x = np.concatenate([p["x_val"] for p in parts])
            y = np.concatenate([p["y_val"] for p in parts])
            u = np.concatenate([p["u_val"] for p in parts])
    else:  # centralised: windows.npz and the normalisation the run used
        d = np.load(windows)
        idx = d[f"{data}{k}"]
        x, y, u, norm = d["x"][idx], d["y"][idx], d["user"][idx], result["normalisation"]
    return x, y.astype(np.int64), u.astype(np.int64), np.asarray(norm["mean"], np.float32), np.asarray(norm["std"], np.float32)


def weights_of(run: Path, result: dict) -> Path:
    """The weights to score: see the module docstring."""
    for name in (("final_model_global_bn.pt",) if "global_bn" in result else ()) + ("final_model.pt", "model.pt"):
        if (run / name).exists():
            return run / name
    raise SystemExit(f"no final_model.pt / model.pt in {run}: weights are not in git, run this where the run "
                     "was trained (fep) or copy the run folder with its weights")


def stored_f1(result: dict, data: str, weights: Path) -> tuple[float, str]:
    """The run's own macro-F1 of the model in `weights`, and where it was read from."""
    if "split" not in result:
        return result[data]["f1_macro"], f"{data}.f1_macro"
    if weights.name == "final_model_global_bn.pt":
        return result["global_bn"][data]["f1_macro"], f"global_bn.{data}.f1_macro"
    key = ("g" if "global_bn" in result else "") + f"{data}_f1"
    return result["history"][result["best_round"] - 1][key], f"history[best_round].{key}"


def stored_gravity_f1(result: dict, data: str, weights: Path) -> float | None:
    """Federated runs since E8 also store the macro-F1 without flat windows (server_app.nonflat_summary): a second
    check of the flat mask, for the models whose round it was recorded at."""
    block = result.get("global_bn", {}) if weights.name == "final_model_global_bn.pt" else \
        (result if "global_bn" not in result else {})
    try:
        return block["nonflat"]["at_best"][data]["f1_macro"]
    except KeyError:
        return None


def score_run(run: Path, data: str, windows: Path, partitions_root: Path, device) -> dict:
    result = json.loads((run / "results.json").read_text())
    weights = weights_of(run, result)
    x, y, u, mean, std = load_windows(result, data, windows, partitions_root)
    model = build_model(result["model"])
    load_state(model, torch.load(weights, map_location="cpu"))
    _, pred = predict(model, ((x - mean) / std).astype(np.float32), device)
    stored, source = stored_f1(result, data, weights)
    flat = flat_mask(x)
    rescored = scores(np.bincount(y * K + pred, minlength=K * K))["f1_macro"]
    check = {"weights": weights.name, "stored": stored, "source": source, "rescored": rescored,
             "ok": abs(stored - rescored) <= CHECK_TOL}
    if (g := stored_gravity_f1(result, data, weights)) is not None:
        g_rescored = scores(np.bincount(y[~flat] * K + pred[~flat], minlength=K * K))["f1_macro"]
        check.update(gravity_stored=g, gravity_rescored=g_rescored,
                     ok=check["ok"] and abs(g - g_rescored) <= CHECK_TOL)
    return {"run": run, "fold": result["fold"], "seed": result["seed"], "y": y, "user": u, "pred": pred,
            "flat": flat, "check": check}


# ------------------------------------------------------------------ summary
def placebo_summary(cm_plac: np.ndarray, cm_grav: np.ndarray, draws: int) -> dict:
    """Mean, 2.5 / 97.5 percentiles of the placebo draws and the share of draws at least as high as the gravity
    score, for macro-F1 and per-class F1, recall and precision."""
    def band(values, observed):
        return {"mean": float(values.mean()), "p2.5": float(np.percentile(values, 2.5)),
                "p97.5": float(np.percentile(values, 97.5)), "share_at_least_gravity": float(np.mean(values >= observed))}

    per_class = {"f1": (f1_per_class(cm_plac), f1_per_class(cm_grav))}
    (rec_p, prec_p), (rec_g, prec_g) = recall_precision(cm_plac), recall_precision(cm_grav)
    per_class.update(recall=(rec_p, rec_g), precision=(prec_p, prec_g))
    return {"draws": draws, "f1_macro": band(macro_f1(cm_plac), macro_f1(cm_grav)),
            **{f"per_class_{m}": {c: band(p[:, i], g[i]) for i, c in enumerate(CLASSES)}
               for m, (p, g) in per_class.items()}}


def summarise_seed(runs: list[dict], draws: int, rng: np.random.Generator) -> dict:
    """Pool the folds of one seed and score all / gravity / flat windows and the two placebos."""
    y = np.concatenate([r["y"] for r in runs])
    pred = np.concatenate([r["pred"] for r in runs])
    flat = np.concatenate([r["flat"] for r in runs])
    fold = np.concatenate([np.full(len(r["y"]), r["fold"]) for r in runs])
    cm_all, cm_grav, cm_flat = confusions(y, pred, np.stack([np.ones_like(flat), ~flat, flat]))
    cm_plac = confusions(y, pred, placebo_masks(fold * K + y, flat, draws, rng))
    cm_plac_class = confusions(y, pred, placebo_masks(y, flat, draws, rng))

    def subset(cm):
        s = scores(cm)
        return {"f1_macro": s["f1_macro"], "accuracy": s["accuracy"],
                "per_class": {c: {m: s["per_class"][c][m] for m in ("f1", "recall", "precision", "support")}
                              for c in CLASSES},
                "confusion_matrix": s["confusion_matrix"]}

    return {"folds": sorted(r["fold"] for r in runs), "windows": int(len(y)), "flat_windows": int(flat.sum()),
            "all": subset(cm_all), "gravity": subset(cm_grav), "flat": subset(cm_flat),
            "placebo": placebo_summary(cm_plac, cm_grav, draws),
            "placebo_class": placebo_summary(cm_plac_class, cm_grav, draws)}


def per_user(runs: list[dict]) -> dict:
    """{user: {class: {windows, flat, recall}}}: recall per user and class, mean over the seeds (a test user is in
    one fold, so every seed scores the same windows with a different model)."""
    acc = defaultdict(lambda: defaultdict(list))
    info = {}
    for r in runs:
        for u in np.unique(r["user"]):
            for c in range(K):
                sel = (r["user"] == u) & (r["y"] == c)
                if sel.any():
                    acc[int(u)][CLASSES[c]].append(float(np.mean(r["pred"][sel] == c)))
                    info[(int(u), CLASSES[c])] = {"windows": int(sel.sum()), "flat": int(r["flat"][sel].sum()),
                                                  "fold": r["fold"]}
    return {u: {c: {**info[(u, c)], "recall": float(np.mean(v)), "seeds": len(v)} for c, v in by_c.items()}
            for u, by_c in sorted(acc.items())}


def user_level(users: dict, cls: str = "LyingDown") -> dict:
    """Mean recall of `cls` over users whose windows of that class are all flat vs. all gravity (E15: a user's
    windows of one activity are never mixed; users with mixed windows are counted apart)."""
    groups = defaultdict(list)
    for u, by_c in users.items():
        if cls in by_c:
            d = by_c[cls]
            kind = "flat" if d["flat"] == d["windows"] else "gravity" if d["flat"] == 0 else "mixed"
            groups[kind].append((u, d["recall"]))
    return {kind: {"users": len(v), "mean_recall": float(np.mean([r for _, r in v])),
                   "recall_by_user": {u: r for u, r in v}} for kind, v in groups.items()}


def per_run(r: dict) -> dict:
    """One run (one fold) on its own: window counts, macro-F1 and per-class F1 of all / gravity / flat windows."""
    flat = r["flat"]
    out = {"run": str(r["run"]), "fold": r["fold"], "seed": r["seed"], "windows": int(len(r["y"])),
           "flat_windows": int(flat.sum()),
           "flat_per_class": {c: int(flat[r["y"] == i].sum()) for i, c in enumerate(CLASSES)}}
    cms = confusions(r["y"], r["pred"], np.stack([np.ones_like(flat), ~flat, flat]))
    for sub, cm in zip(("all", "gravity", "flat"), cms):
        out[sub] = {"f1_macro": float(macro_f1(cm)), "per_class_f1": dict(zip(CLASSES, f1_per_class(cm).tolist())),
                    "per_class_recall": dict(zip(CLASSES, recall_precision(cm)[0].tolist()))}
    return out


def mean_over_seeds(per_seed: dict) -> dict:
    seeds = list(per_seed.values())
    out = {}
    for sub in ("all", "gravity", "flat"):
        out[sub] = {"f1_macro": float(np.mean([s[sub]["f1_macro"] for s in seeds])),
                    "f1_macro_std": float(np.std([s[sub]["f1_macro"] for s in seeds], ddof=1)) if len(seeds) > 1
                    else 0.0,
                    **{f"per_class_{m}": {c: float(np.mean([s[sub]["per_class"][c][m] for s in seeds]))
                                          for c in CLASSES} for m in ("f1", "recall", "precision")}}
    for pl in ("placebo", "placebo_class"):
        out[pl] = {"f1_macro": float(np.mean([s[pl]["f1_macro"]["mean"] for s in seeds])),
                   **{f"per_class_{m}": {c: float(np.mean([s[pl][f"per_class_{m}"][c]["mean"] for s in seeds]))
                                         for c in CLASSES} for m in ("f1", "recall", "precision")}}
    return out


def print_method(name: str, summary: dict, checks: list[dict]) -> None:
    bad = [c for c in checks if not c["ok"]]
    print(f"\n{name}: {len(checks)} runs, check {'OK' if not bad else f'{len(bad)} OFF'} "
          f"(max |re-scored - stored| {max(abs(c['rescored'] - c['stored']) for c in checks):.1e})")
    subs = ("all", "gravity", "placebo", "flat")
    print(f"  {'':<10} " + " ".join(f"{s:>8}" for s in subs) + "   (F1; recall in brackets: mean over seeds)")
    print(f"  {'macro':<10} " + " ".join(f"{summary[s]['f1_macro']:>8.3f}" for s in subs))
    for c in CLASSES:
        print(f"  {c:<10} " + " ".join(f"{summary[s]['per_class_f1'][c]:>8.3f}" for s in subs)
              + "   (" + " ".join(f"{summary[s]['per_class_recall'][c]:.2f}" for s in subs) + ")")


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
    p.add_argument("--expect-runs", type=int, help="fail unless every method has exactly this many runs (E16: 15)")
    args = p.parse_args()
    if args.data == "test":
        print("NOTE: scoring the TEST users of models already chosen (E16's final numbers).")

    device = get_device()
    report = {"data": args.data, "flat_threshold": FLAT_THRESHOLD, "placebo_seed": args.placebo_seed, "methods": {}}
    failed = False
    for name, run_dirs in find_runs(args.paths).items():
        runs = [score_run(r, args.data, args.windows, args.partitions_root, device) for r in run_dirs]
        by_seed = defaultdict(list)
        for r in runs:
            by_seed[r["seed"]].append(r)
        folds = {s: sorted(r["fold"] for r in rs) for s, rs in by_seed.items()}
        if len({tuple(f) for f in folds.values()}) > 1 or any(len(f) != len(set(f)) for f in folds.values()):
            raise SystemExit(f"{name}: seeds cover different folds {folds}: pooled scores would not be comparable")
        if args.expect_runs is not None and len(runs) != args.expect_runs:
            raise SystemExit(f"{name}: {len(runs)} runs, expected {args.expect_runs}")
        # one random stream per (method, seed): the draws do not depend on the other paths given
        per_seed = {int(s): summarise_seed(rs, args.draws, np.random.default_rng(
                        [args.placebo_seed, zlib.crc32(name.encode()), int(s)]))
                    for s, rs in sorted(by_seed.items())}
        users = per_user(runs)
        checks = [{"run": str(r["run"]), **r["check"]} for r in runs]
        summary = mean_over_seeds(per_seed)
        report["methods"][name] = {"runs": len(runs), "checks": checks, "summary": summary,
                                   "user_level": {c: user_level(users, c) for c in ("LyingDown", "Sitting", "Standing")},
                                   "per_seed": per_seed, "per_run": [per_run(r) for r in runs], "per_user": users}
        print_method(name, summary, checks)
        ld = report["methods"][name]["user_level"]["LyingDown"]
        print("  LyingDown recall by user: " + ", ".join(f"{k} {v['mean_recall']:.2f} ({v['users']} users)"
                                                      for k, v in sorted(ld.items())))
        failed |= any(not c["ok"] for c in checks)

    if failed and not args.allow_mismatch:
        raise SystemExit("\nre-scored macro-F1 differs from a run's stored number by more than "
                         f"{CHECK_TOL}: wrong weights, data or normalisation? (--allow-mismatch to write anyway)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

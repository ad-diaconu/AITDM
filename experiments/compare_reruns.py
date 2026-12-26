"""Does a re-run reproduce committed results? Paired by (fold, seed), per method (E16 step 1).

    python experiments/compare_reruns.py --out outputs/wisdm_fl_e16/reproduction.json \
        --pair "centralised FCN" outputs/wisdm_e16/fcn outputs/wisdm/fcn \
        --pair "S2 K5 FedAvg" outputs/wisdm_fl_e16/s2_K5/fcn-fedavg-e16 outputs/wisdm_fl/s2_K5/fcn-fedavg \
        --pair "S2 K5 FedBN personalised" outputs/wisdm_fl_e16/s2_K5/fcn-fedbn-e16 outputs/wisdm_fl/s2_K5/fcn-fedbn \
        --pair "S2 K5 FedBN global BN" outputs/wisdm_fl_e16/s2_K5/fcn-fedbn-e16 outputs/wisdm_fl/s2_K5/fcn-fedbn global_bn

Each --pair is NAME NEW OLD [SUB] (SUB = global_bn for FedBN's global-BN numbers). For test and validation macro-F1:
mean ± std of both, the paired difference new - old (mean, sd, wins, Wilcoxon p) and summarize_fl.equivalence
(90 % t-CI over the fold means, margin ±0.01). Also how often the same epoch / round was selected, and the pooled
test F1 per class and LyingDown recall (fold-pooled confusion matrix per seed, mean over seeds).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_fl import EQUIV_MARGIN, equivalence  # noqa: E402

CLASSES = ["Walking", "Jogging", "Stairs", "Sitting", "Standing", "LyingDown"]


def load(folder: Path) -> dict:
    out = {}
    for p in sorted(folder.glob("fold*/seed*/results.json")):
        r = json.loads(p.read_text())
        out[(r["fold"], r["seed"])] = r
    return out


def part(r: dict, sub: str | None) -> dict:
    return r[sub] if sub else r


def pooled(runs: dict, sub: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Per-class test F1 and recall of the fold-pooled confusion matrix of each seed, mean over seeds."""
    by_seed: dict[int, np.ndarray] = {}
    for (_, seed), r in runs.items():
        by_seed[seed] = by_seed.get(seed, np.zeros((6, 6))) + np.array(part(r, sub)["test"]["confusion_matrix"])
    f1, rec = [], []
    for cm in by_seed.values():
        tp = np.diag(cm)
        f1.append(np.divide(2 * tp, cm.sum(0) + cm.sum(1), out=np.zeros(6), where=(cm.sum(0) + cm.sum(1)) > 0))
        rec.append(np.divide(tp, cm.sum(1), out=np.zeros(6), where=cm.sum(1) > 0))
    return np.mean(f1, 0), np.mean(rec, 0)


def compare(new: dict, old: dict, sub: str | None) -> dict:
    keys = sorted(new.keys() & old.keys())
    row = {"pairs": len(keys), "only_new": len(new.keys() - old.keys()), "only_old": len(old.keys() - new.keys())}
    for split in ("test", "val"):
        a = {k: part(new[k], sub)[split]["f1_macro"] for k in keys}
        b = {k: part(old[k], sub)[split]["f1_macro"] for k in keys}
        d = np.array([a[k] - b[k] for k in keys])
        eq = equivalence(a, b) or {}
        row[split] = {"new_mean": float(np.mean(list(a.values()))), "new_std": float(np.std(list(a.values()), ddof=1)),
                      "old_mean": float(np.mean(list(b.values()))), "old_std": float(np.std(list(b.values()), ddof=1)),
                      "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)), "wins": int((d > 0).sum()),
                      "wilcoxon_p": float(wilcoxon(d).pvalue) if np.any(d) else 1.0,
                      "ci90": eq.get("ci90"), "reading": eq.get("reading")}
    def selected(r):
        return part(r, sub)["best_round"] if sub else r.get("best_round", r.get("best_epoch"))
    row["same_selection"] = int(sum(selected(new[k]) == selected(old[k]) for k in keys))
    (f1_new, rec_new), (f1_old, rec_old) = pooled({k: new[k] for k in keys}, sub), pooled({k: old[k] for k in keys}, sub)
    row["pooled_test_f1"] = {"new": dict(zip(CLASSES, f1_new.tolist())), "old": dict(zip(CLASSES, f1_old.tolist()))}
    row["pooled_test_recall"] = {"new": dict(zip(CLASSES, rec_new.tolist())), "old": dict(zip(CLASSES, rec_old.tolist()))}
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pair", nargs="+", action="append", required=True, metavar="NAME NEW OLD [SUB]")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {"margin": EQUIV_MARGIN, "methods": {}}
    for spec in args.pair:
        if len(spec) not in (3, 4):
            raise SystemExit(f"--pair needs NAME NEW OLD [SUB], got {spec}")
        name, new_dir, old_dir = spec[:3]
        sub = spec[3] if len(spec) == 4 else None
        new, old = load(Path(new_dir)), load(Path(old_dir))
        if not new or not old:
            raise SystemExit(f"{name}: no runs in {new_dir if not new else old_dir}")
        row = {"new": new_dir, "old": old_dir, "sub": sub, **compare(new, old, sub)}
        report["methods"][name] = row
        t = row["test"]
        print(f"{name:26} n={row['pairs']:>2}  test {t['new_mean']:.3f} ± {t['new_std']:.3f} vs {t['old_mean']:.3f} ± "
              f"{t['old_std']:.3f}  diff {t['mean_diff']:+.4f} ({t['wins']}/{row['pairs']}, p {t['wilcoxon_p']:.2f}) "
              f"CI90 [{t['ci90'][0]:+.4f}, {t['ci90'][1]:+.4f}] {t['reading']}  | val diff {row['val']['mean_diff']:+.4f}"
              f"  | same selection {row['same_selection']}/{row['pairs']}  | LyingDown F1 "
              f"{row['pooled_test_f1']['new']['LyingDown']:.3f} vs {row['pooled_test_f1']['old']['LyingDown']:.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

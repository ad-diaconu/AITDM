"""Pick a Stage 2 strategy's hyperparameter on fold 0's VALIDATION users (Fep/jobs/fl_tune.sbatch).

    python experiments/summarize_tuning.py                      # outputs/wisdm_fl_tune -> tuning.json

For every experiment (<split>_K<K>) and strategy, the tuned value is the one with the highest validation
macro-F1 at the selected round, averaged over the seeds of fold 0. Test numbers are never read. A value at the
edge of its grid is flagged (extend the grid on that side before using it), and so is a value whose best round
was in the last `patience` rounds of the budget in at least half of the seeds (the budget, not the method, may
limit it), and a value whose validation macro-F1 was NaN in some round (a diverged server optimiser).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# the run-config key that each tuned strategy varies (fl_app/pyproject.toml)
TUNED_KEY = {"fedprox": "proximal-mu", "fedavgm": "server-momentum", "fedadam": "server-lr",
             "fedyogi": "server-lr", "qfedavg": "qfedavg-q", "fedtrimmedavg": "trim-beta"}


def load(root: Path) -> dict:
    """{experiment: {(strategy, value): [run, ...]}} for fold 0; untuned strategies get value None."""
    out: dict = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.glob("*/*/fold0/seed*/results.json")):
        r = json.loads(path.read_text())
        key = TUNED_KEY.get(r["strategy"])
        value = r.get("stage2", {}).get(key) if key else None
        name = f"{r['model']}-{r['strategy']}" + ("-localbn" if r.get("local_bn") and r["strategy"] != "fedbn" else "")
        out[path.parts[-5]][(name, value)].append(r)
    return out


def main() -> None:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--root", type=Path, default=REPO / "outputs/wisdm_fl_tune")
    p.add_argument("--out", type=Path, default=None, help="default: <root>/tuning.json")
    args = p.parse_args()

    summary = {}
    for exp, by_value in sorted(load(args.root).items()):
        grids = defaultdict(dict)
        for (name, value), runs in by_value.items():
            val = [r["val"]["f1_macro"] for r in runs]
            late = [r["best_round"] > r["rounds_run"] - int(r["config"]["patience"]) for r in runs]
            grids[name][value] = {"val_f1_mean": float(np.mean(val)), "val_f1_std": float(np.std(val, ddof=1))
                                  if len(val) > 1 else 0.0, "seeds": sorted(r["seed"] for r in runs),
                                  "best_rounds": [r["best_round"] for r in sorted(runs, key=lambda r: r["seed"])],
                                  "best_round_late": int(sum(late)),
                                  # any non-finite value in a round (loss too: E8 FedAvgM had finite F1
                                  # but NaN val/test loss from negative BN variances)
                                  "nan_rounds": int(sum(any(isinstance(v, float) and not np.isfinite(v)
                                                            for v in h.values())
                                                        for r in runs for h in r["history"]))}
        summary[exp] = {}
        for name, grid in sorted(grids.items()):
            entry = {"key": TUNED_KEY.get(name.split("-")[1]),
                     "grid": {str(v): s for v, s in sorted(grid.items(), key=lambda t: (t[0] is None, t[0]))}}
            if entry["key"]:
                values = sorted(v for v in grid if v is not None)
                ok = [v for v in values if not np.isnan(grid[v]["val_f1_mean"])]
                best = max(ok, key=lambda v: grid[v]["val_f1_mean"])
                entry.update({"chosen": best, "at_grid_edge": len(values) > 1 and best in (values[0], values[-1]),
                              "budget_limited": 2 * grid[best]["best_round_late"] >= len(grid[best]["seeds"]),
                              "nan_values": [v for v in values if grid[v]["nan_rounds"]]})
            summary[exp][name] = entry

    out = args.out or args.root / "tuning.json"
    out.write_text(json.dumps(summary, indent=1))
    for exp, methods in summary.items():
        print(f"== {exp} (fold 0, validation macro-F1, mean over seeds)")
        for name, e in methods.items():
            cells = ", ".join(f"{v}: {s['val_f1_mean']:.3f}" + ("*" if s["best_round_late"] else "")
                              for v, s in e["grid"].items())
            chosen = (f" -> {e['key']} = {e['chosen']}" + (" [AT GRID EDGE]" if e["at_grid_edge"] else "")
                      + (" [BUDGET]" if e["budget_limited"] else "")
                      + (f" [NaN at {e['nan_values']}]" if e["nan_values"] else "")) if "chosen" in e else ""
            print(f"  {name:20s} {cells}{chosen}")
    print(f"(* = best round in the last `patience` rounds in some seed) -> {out}")


if __name__ == "__main__":
    main()

"""Summarise the federated runs and compare them with the centralised baseline.

    python experiments/summarize_fl.py

Reads  outputs/wisdm_fl/<split>_K<K>/<method>/fold<f>/seed<s>/results.json  (run_seeds.py)
       outputs/wisdm/<model>/fold<f>/seed<s>/{results.json, model.pt}       (centralised.py)
       data/partitions/wisdm/<split>_K<K>/fold<f>/{meta.json, test.npz}
Writes outputs/wisdm_fl/summary_fl.json and the self-contained outputs/wisdm_fl/report.html.

The centralised models are re-evaluated on every client's test users, so per-client fairness
numbers exist for the centralised baseline too (same windows, same normalisation); without their
model.pt, --skip-central-reeval leaves those per-client numbers out.
Every method <model>-<strategy>[-localbn][-tag] other than FedAvg is also compared with
<model>-fedavg[-tag] of the same experiment (paired over fold x seed). Holm families are per
experiment; a tag given with --own-family (e.g. E8's `--own-family e8`) gets its own families in
each experiment, so that run list neither changes nor is diluted by the Stage 1 methods (and their
tags, e.g. -r80, -e3) in the same folder. Per family group:
  * main: every method vs the centralised model, and vs <model>-fedavg[-tag]
  * fairness: worst-client macro-F1 vs <model>-fedavg[-tag]
  * vs FedBN: every method vs <model>-fedbn[-tag] (personalised; a local-BN method's global-BN
    variant vs FedBN's global-BN variant). Each also gets an equivalence reading: the 90 % t-interval
    of the fold-level mean difference (seeds averaged per fold, so the 5 folds are the units) is
    "equivalent" inside +-EQUIV_MARGIN, "different" if it excludes 0, otherwise "inconclusive".
  * non-flat: runs that recorded the E15 flat windows separately ("nonflat" in results.json) are
    also compared on test macro-F1 without them, at the round selected on non-flat validation
    macro-F1: vs FedAvg and vs FedBN (sensitivity of the result to the flat windows).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import REPO, Central, holm, mean_std, paired, per_client_from_users  # noqa: E402

from aitdm_fl.task import CLASSES  # noqa: E402

EQUIV_MARGIN = 0.01  # macro-F1; pre-registered for E8 (FedProx + local BN vs FedBN)
SPLIT_NAMES = {"s0": "S0 IID", "s1": "S1 natural", "s2": "S2 user-Dirichlet α=0.3",
               "s3": "S3 window-Dirichlet α=0.3"}


def _split_name(method: str, model: str, strategy: str) -> tuple[bool, str]:
    """<model>-<strategy>[-localbn][-tag] -> (local_bn, "" or "-<tag>")."""
    rest = method[len(f"{model}-{strategy}"):]
    local_bn = rest.startswith("-localbn")
    return local_bn, rest[len("-localbn"):] if local_bn else rest


def fedavg_reference(method: str, model: str, strategy: str) -> str | None:
    """<model>-<strategy>[-localbn][-tag] -> <model>-fedavg[-tag]; None for FedAvg itself."""
    local_bn, tag = _split_name(method, model, strategy)
    if strategy == "fedavg" and not local_bn:
        return None
    return f"{model}-fedavg{tag}"


def fedbn_reference(method: str, model: str, strategy: str) -> str | None:
    """<model>-<strategy>[-localbn][-tag] -> <model>-fedbn[-tag]; None for FedBN and plain FedAvg
    (FedAvg vs FedBN is already FedBN's comparison with FedAvg)."""
    local_bn, tag = _split_name(method, model, strategy)
    if strategy == "fedbn" or (strategy == "fedavg" and not local_bn):
        return None
    return f"{model}-fedbn{tag}"


def method_tag(method: str, model: str, strategy: str) -> str:
    return _split_name(method, model, strategy)[1]


def equivalence(a: dict, b: dict, margin: float = EQUIV_MARGIN) -> dict | None:
    """a, b: {(fold, seed): value}. 90 % t-interval of the mean over folds of the per-fold mean
    difference a - b (seeds averaged within a fold); equivalent if it lies inside +-margin."""
    by_fold = defaultdict(list)
    for key in a.keys() & b.keys():
        by_fold[key[0]].append(a[key] - b[key])
    d = np.array([np.mean(v) for _, v in sorted(by_fold.items())])
    if len(d) < 2:
        return None
    half = float(t_dist.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    lo, hi = float(d.mean()) - half, float(d.mean()) + half
    reading = "equivalent" if -margin < lo and hi < margin else "different" if lo > 0 or hi < 0 else "inconclusive"
    return {"folds": len(d), "mean_diff": float(d.mean()), "ci90": [lo, hi], "margin": margin,
            "reading": reading}


def summarise(runs: list[dict], central_by_key: dict, central: Central, pdirs: dict, k: int,
              test_key: str = "test", val_key: str = "val", sub: str | None = None) -> dict:
    """Summary of one method (runs over folds x seeds). `sub` = 'global_bn' for FedBN global-BN."""
    def part(r):
        return r[sub] if sub else r
    test_f1 = {(r["fold"], r["seed"]): part(r)["test"]["f1_macro"] for r in runs}
    worst, spread, below, median = [], [], [], []
    for r in runs:
        f1s = [c["test"]["f1_macro"] for c in part(r)["per_client"].values()]
        worst.append(min(f1s))
        spread.append(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0)
        acc = np.array(list(part(r)["test_per_user_accuracy"].values()))
        below.append(float((acc < 0.5).mean()))
        median.append(float(np.median(acc)))
    best = [part(r)["best_round"] if sub else r["best_round"] for r in runs]
    comm = [r["comm_mb_per_round_fedbn_net" if r.get("local_bn", r["strategy"] == "fedbn") and not sub
              else "comm_mb_per_round"]
            for r in runs]
    nf = [part(r).get("nonflat") for r in runs]
    out = {
        "runs": len(runs),
        "metrics": {
            "val_f1": mean_std([part(r)["val"]["f1_macro"] for r in runs]),
            "test_f1": mean_std(list(test_f1.values())),
            "test_bacc": mean_std([part(r)["test"]["balanced_accuracy"] for r in runs]),
            "test_acc": mean_std([part(r)["test"]["accuracy"] for r in runs]),
            "worst_client_f1": mean_std(worst), "client_f1_std": mean_std(spread),
            "median_user_acc": mean_std(median), "users_below_50": mean_std(below),
            "best_round": mean_std(best), "mb_to_best": mean_std([b * c for b, c in zip(best, comm)]),
            "train_seconds": mean_std([r["train_seconds"] for r in runs]),
        },
        "per_class": {c: mean_std([part(r)["test"]["per_class"][c]["f1"] for r in runs]) for c in CLASSES},
        "confusion": np.sum([part(r)["test"]["confusion_matrix"] for r in runs], axis=0).tolist(),
        "confusion_val": np.sum([part(r)["val"]["confusion_matrix"] for r in runs], axis=0).tolist(),
        "client_f1": [c["test"]["f1_macro"] for r in runs for c in part(r)["per_client"].values()],
        "client_users": [c["test_users"] for r in runs for c in part(r)["per_client"].values()],
        "by_run": {f"{f}-{s}": v for (f, s), v in test_f1.items()},
        "by_run_worst": {f"{r['fold']}-{r['seed']}": w for r, w in zip(runs, worst)},
        "hit_round_limit": float(np.mean([(part(r)["stop_round"] if sub else r["stop_round"]) == r["rounds_run"]
                                          and (part(r)["best_round"] if sub else r["best_round"]) > r["rounds_run"] - int(r["config"]["patience"])
                                          for r in runs])),
    }
    if any(nf) and not all(nf):
        print(f"WARNING: {runs[0]['model']}-{runs[0]['strategy']} ({sub or 'main'}): {sum(map(bool, nf))} of "
              f"{len(nf)} runs have non-flat scores; the method's non-flat numbers are left out")
    if all(nf):
        out["metrics"].update({
            "test_f1_nonflat_at_best": mean_std([x["at_best"]["test"]["f1_macro"] for x in nf]),
            "val_f1_nonflat": mean_std([x["selected"]["val"]["f1_macro"] for x in nf]),
            "test_f1_nonflat": mean_std([x["selected"]["test"]["f1_macro"] for x in nf])})
        out["by_run_nonflat"] = {f"{r['fold']}-{r['seed']}": x["selected"]["test"]["f1_macro"] for r, x in zip(runs, nf)}
    if not sub:
        hist = defaultdict(list)
        for r in runs:
            for h in r["history"]:
                for key, v in h.items():
                    if key != "round":
                        hist[key].append((h["round"], v))
        rounds = max(len(r["history"]) for r in runs)
        out["curves"] = {key: {"mean": [float(np.mean([v for rr, v in vals if rr == i])) for i in range(1, rounds + 1)],
                               "std": [float(np.std([v for rr, v in vals if rr == i], ddof=1)) for i in range(1, rounds + 1)]}
                         for key, vals in hist.items()}
        out["stop_round"] = mean_std([r["stop_round"] for r in runs])
    model = runs[0]["model"]
    if central_by_key is not None:
        out["vs_central"] = paired(test_f1, central_by_key[model])
    return out


def central_summary(central: Central, model: str, pdirs: dict, k: int) -> dict:
    """Centralised baseline on the same test users, with per-client numbers for this split."""
    runs = [r for (m, f, s), r in central.results.items() if m == model]
    worst, spread, client_f1, client_users = [], [], [], []
    for r in runs:
        pdir = pdirs[r["fold"]]
        meta = json.loads((pdir / "meta.json").read_text())
        owner = {u: c["client"] for c in meta["clients"] for u in c["test_users"]}
        cms = central.user_cms(model, r["fold"], r["seed"], pdir)["cms"]
        f1s = per_client_from_users(cms, owner, k)
        worst.append(min(f1s))
        spread.append(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0)
        client_f1 += f1s
        client_users += [len(c["test_users"]) for c in meta["clients"]]
    return {"worst_client_f1": mean_std(worst), "client_f1_std": mean_std(spread),
            "client_f1": client_f1, "client_users": client_users}


def partition_summary(root: Path) -> dict:
    metas = [json.loads(p.read_text()) for p in sorted(root.glob("fold*/meta.json"))]
    return {"jsd_mean": mean_std([m["jsd_mean"] for m in metas]), "jsd_max": float(max(m["jsd_max"] for m in metas)),
            "fold0": [{"train_windows": c["train_windows"], "train_users": len(c["train_users"]),
                       "val_users": len(c["val_users"]), "test_users": len(c["test_users"]),
                       "share": c["train_label_share"]} for c in metas[0]["clients"]],
            "size_cv": mean_std([np.std(w := [c["train_windows"] for c in m["clients"]]) / np.mean(w) for m in metas]),
            "missing_classes": mean_std([sum(s == 0 for s in c["train_label_share"]) for m in metas for c in m["clients"]])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fl", type=Path, default=REPO / "outputs/wisdm_fl")
    p.add_argument("--central", type=Path, default=REPO / "outputs/wisdm")
    p.add_argument("--partitions", type=Path, default=REPO / "data/partitions/wisdm")
    p.add_argument("--template", type=Path,
                   default=Path(__file__).parent / "templates" / "report_fl_template.html")
    p.add_argument("--skip-central-reeval", action="store_true",
                   help="do not re-evaluate the centralised models per client (needs their model.pt); "
                        "the paired comparison with them uses their results.json and still runs")
    p.add_argument("--own-family", nargs="*", default=[], metavar="TAG",
                   help="tags whose methods form their own Holm families (default: one per experiment)")
    args = p.parse_args()
    own = {f"-{t}" for t in args.own_family}

    central = Central(args.central, args.partitions)
    central_f1 = {m: {(f, s): r["test"]["f1_macro"] for (mm, f, s), r in central.results.items() if mm == m}
                  for m in ("fcn", "lstm")}
    central_stage1 = {}
    for m in ("fcn", "lstm"):
        rs = [r for (mm, _, _), r in central.results.items() if mm == m]
        central_stage1[m] = {
            "val_f1": mean_std([r["val"]["f1_macro"] for r in rs]), "test_f1": mean_std([r["test"]["f1_macro"] for r in rs]),
            "test_bacc": mean_std([r["test"]["balanced_accuracy"] for r in rs]),
            "test_acc": mean_std([r["test"]["accuracy"] for r in rs]),
            "best_epoch": mean_std([r["best_epoch"] for r in rs]),
            "per_class": {c: mean_std([r["test"]["per_class"][c]["f1"] for r in rs]) for c in CLASSES},
            "confusion": np.sum([r["test"]["confusion_matrix"] for r in rs], axis=0).tolist(),
            "confusion_val": np.sum([r["val"]["confusion_matrix"] for r in rs], axis=0).tolist(),
            "by_run": {f"{r['fold']}-{r['seed']}": r["test"]["f1_macro"] for r in rs},
            "median_user_acc": mean_std([np.median(list(r["test_per_user_accuracy"].values())) for r in rs]),
            "users_below_50": mean_std([np.mean(np.array(list(r["test_per_user_accuracy"].values())) < 0.5) for r in rs]),
            "curves": None}

    groups = defaultdict(list)
    for path in sorted(args.fl.glob("*_K*/*/fold*/seed*/results.json")):
        exp, method = path.parts[-5], path.parts[-4]
        groups[(exp, method)].append(json.loads(path.read_text()))

    experiments = {}
    for (exp, method), runs in sorted(groups.items()):
        split, k = exp.split("_K")[0], int(exp.split("_K")[1].split("-")[0])
        pdirs = {f: args.partitions / exp / f"fold{f}" for f in range(5)}
        e = experiments.setdefault(exp, {"split": split, "split_name": SPLIT_NAMES.get(split, split), "K": k,
                                         "methods": {}, "partition": partition_summary(args.partitions / exp)})
        e["methods"][method] = summarise(runs, central_f1, central, pdirs, k)
        e["methods"][method]["model"], e["methods"][method]["strategy"] = runs[0]["model"], runs[0]["strategy"]
        tag = method_tag(method, runs[0]["model"], runs[0]["strategy"])
        e["methods"][method]["family"] = tag if tag in own else ""
        if "global_bn" in runs[0]:
            g = summarise(runs, central_f1, central, pdirs, k, sub="global_bn")
            g["model"], g["strategy"] = runs[0]["model"], "fedbn-globalbn"
            g["family"] = tag if tag in own else ""
            e["methods"][f"{method}-globalbn"] = g
            e["methods"][method]["fedbn_distinct_bn"] = float(np.mean([r["fedbn_check"]["distinct"] for r in runs]))
        if k > 1 and not args.skip_central_reeval:
            for m in ("fcn", "lstm"):
                e.setdefault("central", {})[m] = central_summary(central, m, pdirs, k)

    def by_run(e, name, key="by_run"):
        return {tuple(map(int, kk.split("-"))): v for kk, v in e["methods"][name][key].items()}

    # paired tests: Holm families per experiment (split, K) and tag (see the module docstring)
    for exp, e in experiments.items():
        families = defaultdict(lambda: {"main": [], "fair": [], "fedbn": [], "nonflat": []})
        for name, s in e["methods"].items():
            if s.get("vs_central"):
                s["vs_central"]["label"] = f"{name} vs centralised {s['model'].upper()}"
                families[s["family"]]["main"].append(s["vs_central"])
        for method, s in list(e["methods"].items()):
            if s["strategy"] == "fedbn-globalbn":
                continue
            avg = fedavg_reference(method, s["model"], s["strategy"])
            if avg is None or avg not in e["methods"]:
                continue
            for variant in (method, f"{method}-globalbn"):
                if variant not in e["methods"]:
                    continue
                t = paired(by_run(e, variant), by_run(e, avg))
                if t:
                    t["label"] = f"{variant} vs {avg}"
                    e["methods"][variant]["vs_fedavg"] = t
                    families[s["family"]]["main"].append(t)
                if "by_run_nonflat" in e["methods"][variant] and "by_run_nonflat" in e["methods"][avg]:
                    tn = paired(by_run(e, variant, "by_run_nonflat"), by_run(e, avg, "by_run_nonflat"))
                    if tn:
                        tn["label"] = f"non-flat: {variant} vs {avg}"
                        e["methods"][variant]["vs_fedavg_nonflat"] = tn
                        families[s["family"]]["nonflat"].append(tn)
                # fairness: worst-client macro-F1 of the same run (separate family)
                tw = paired(by_run(e, variant, "by_run_worst"), by_run(e, avg, "by_run_worst"))
                if tw:
                    tw["label"] = f"worst client: {variant} vs {avg}"
                    e["methods"][variant]["vs_fedavg_worst"] = tw
                    families[s["family"]]["fair"].append(tw)
        for method, s in list(e["methods"].items()):
            if s["strategy"] == "fedbn-globalbn":
                continue
            bn = fedbn_reference(method, s["model"], s["strategy"])
            if bn is None or bn not in e["methods"]:
                continue
            pairs = [(method, bn)]
            if f"{method}-globalbn" in e["methods"] and f"{bn}-globalbn" in e["methods"]:
                pairs.append((f"{method}-globalbn", f"{bn}-globalbn"))
            for variant, ref in pairs:
                t = paired(by_run(e, variant), by_run(e, ref))
                if t:
                    t["label"] = f"{variant} vs {ref}"
                    e["methods"][variant]["vs_fedbn"] = t
                    families[s["family"]]["fedbn"].append(t)
                eq = equivalence(by_run(e, variant), by_run(e, ref))
                if eq:
                    eq["label"] = f"{variant} vs {ref}"
                    e["methods"][variant]["equiv_fedbn"] = eq
                if "by_run_nonflat" in e["methods"][variant] and "by_run_nonflat" in e["methods"][ref]:
                    tn = paired(by_run(e, variant, "by_run_nonflat"), by_run(e, ref, "by_run_nonflat"))
                    if tn:
                        tn["label"] = f"non-flat: {variant} vs {ref}"
                        e["methods"][variant]["vs_fedbn_nonflat"] = tn
                        families[s["family"]]["nonflat"].append(tn)
                    eqn = equivalence(by_run(e, variant, "by_run_nonflat"), by_run(e, ref, "by_run_nonflat"))
                    if eqn:
                        eqn["label"] = f"non-flat: {variant} vs {ref}"
                        e["methods"][variant]["equiv_fedbn_nonflat"] = eqn
        for fam in families.values():
            for tests in fam.values():
                holm(tests)

    checks = {"central_models_reevaluated": len(central.cache),
              "central_reeval_windows_differing": sum(v["windows_differing"] for v in central.cache.values()),
              "central_reeval_max_f1_diff": max((v["f1_diff"] for v in central.cache.values()), default=0.0)}
    summary = {"classes": CLASSES, "central": central_stage1, "experiments": experiments, "checks": checks,
               "split_names": SPLIT_NAMES}
    (args.fl / "summary_fl.json").write_text(json.dumps(summary), encoding="utf-8")
    html = args.template.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(summary))
    (args.fl / "report.html").write_text(html, encoding="utf-8")

    print(f"centralised re-evaluation vs Stage 1: {checks['central_reeval_windows_differing']} windows differ "
          f"over {checks['central_models_reevaluated']} models, max |dF1| {checks['central_reeval_max_f1_diff']:.4f}")
    for m in ("fcn", "lstm"):
        c = central_stage1[m]["test_f1"]
        print(f"central {m:4s}: test F1 {c['mean']:.3f}±{c['std']:.3f}")
    for exp, e in experiments.items():
        print(f"--- {exp} ({e['split_name']}, K={e['K']}), JSD {e['partition']['jsd_mean']['mean']:.3f}")
        for name, s in e["methods"].items():
            mt, vc = s["metrics"], s.get("vs_central") or {}
            vf = s.get("vs_fedavg") or {}
            print(f"  {name:22s} n={s['runs']:2d} test F1 {mt['test_f1']['mean']:.3f}±{mt['test_f1']['std']:.3f} "
                  f"worst client {mt['worst_client_f1']['mean']:.3f} best rnd {mt['best_round']['mean']:4.1f} | "
                  f"vs central {vc.get('mean_diff', float('nan')):+.3f} ({vc.get('wins', '-')}/{vc.get('pairs', '-')}, "
                  f"p_holm {vc.get('p_holm', float('nan')):.3f})"
                  + (f" | vs FedAvg {vf['mean_diff']:+.3f} ({vf['wins']}/{vf['pairs']}, p_holm {vf.get('p_holm', float('nan')):.3f})" if vf else "")
                  + (f" | vs FedBN {s['vs_fedbn']['mean_diff']:+.3f} ({s['vs_fedbn']['wins']}/{s['vs_fedbn']['pairs']}, p_holm {s['vs_fedbn'].get('p_holm', float('nan')):.3f})" if s.get('vs_fedbn') else "")
                  + (f" | vs FedBN {s['equiv_fedbn']['reading']} CI90 [{s['equiv_fedbn']['ci90'][0]:+.3f}, {s['equiv_fedbn']['ci90'][1]:+.3f}]" if s.get('equiv_fedbn') else "")
                  + (f" | non-flat test F1 {mt['test_f1_nonflat']['mean']:.3f}" if 'test_f1_nonflat' in mt else "")
                  + (f" vs FedAvg {s['vs_fedavg_nonflat']['mean_diff']:+.3f} (p_holm {s['vs_fedavg_nonflat'].get('p_holm', float('nan')):.3f})" if s.get('vs_fedavg_nonflat') else "")
                  + (f" vs FedBN {s['vs_fedbn_nonflat']['mean_diff']:+.3f} (p_holm {s['vs_fedbn_nonflat'].get('p_holm', float('nan')):.3f})" if s.get('vs_fedbn_nonflat') else "")
                  + (f" | worst-client vs FedAvg {s['vs_fedavg_worst']['mean_diff']:+.3f} ({s['vs_fedavg_worst']['wins']}/{s['vs_fedavg_worst']['pairs']}, p_holm {s['vs_fedavg_worst'].get('p_holm', float('nan')):.3f})" if s.get('vs_fedavg_worst') else "")
                  + (f" | hit round limit {s['hit_round_limit']*100:.0f}%" if s.get('hit_round_limit') else ""))
    print(f"wrote {args.fl / 'summary_fl.json'} and {args.fl / 'report.html'}")


if __name__ == "__main__":
    main()

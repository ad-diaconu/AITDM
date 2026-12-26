"""Flower ServerApp: aggregation with the strategy selected by run config `strategy` (FedAvg for
both FedAvg and FedBN: FedBN clients ignore the averaged BN values), optional central
differential privacy, exact pooled metrics from summed client confusion counts, and selection
of the best round on federated validation macro-F1 (early stopping with `patience`, applied to
the per-round curve). Writes results.json in the format of the centralised runs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import (
    Grid,
    NeighboringRelation,
    PrivacyConfig,
    RdpAccountant,
    SamplingMethod,
    ServerApp,
)
from flwr.serverapp.strategy import (
    DifferentialPrivacyServerSideFixedClipping,
    FedAdam,
    FedAvg,
    FedAvgM,
    FedMedian,
    FedProx,
    FedTrimmedAvg,
    FedYogi,
    Krum,
    QFedAvg,
)

from aitdm_fl.task import (bn_state, build_model, meta, run_config, scores, set_seed, shared_state,
                           uses_local_bn)

app = ServerApp()
PREFIXES = ("val", "test", "gval", "gtest")
STRATEGIES = ["fedavg", "fedbn", "fedprox", "fedavgm", "fedadam", "fedyogi",
              "fedmedian", "fedtrimmedavg", "krum", "qfedavg"]


class _AverageBuffers:
    """For FedAdam / FedYogi: the server optimiser steps only the trained weights; the BatchNorm
    running statistics (`buffer_keys`) take the plain weighted average, as in FedAvg.

    flwr applies the optimiser step to every array it receives. With tau = 1e-3 a coordinate moves
    by at most about eta per round, so the global model's running means and variances stay near
    their initial 0 / 1 (E8 tuning: running_var ~1.1-1.9 vs. ~5 with FedAvg) and it is evaluated
    with the wrong normalisation. The average is the one flwr computes before the optimiser step."""

    def __init__(self, *args, buffer_keys=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.buffer_keys = frozenset(buffer_keys)
        self._averaged_buffers = {}

    def _compute_deltat_and_mt(self, aggregated_arrayrecord):
        self._averaged_buffers = {key: aggregated_arrayrecord[key] for key in self.buffer_keys
                                  if key in aggregated_arrayrecord}
        return super()._compute_deltat_and_mt(aggregated_arrayrecord)

    def aggregate_train(self, server_round, replies):
        arrays, metrics = super().aggregate_train(server_round, replies)
        if arrays is not None:
            for key, value in self._averaged_buffers.items():
                arrays[key] = value
        self._averaged_buffers = {}
        return arrays, metrics


class _KeepAverage(FedAvg):
    """For FedAvgM, which has no _compute_deltat_and_mt hook: sits between FedAvgM and FedAvg in the
    MRO and keeps FedAvg's plain weighted average of the BatchNorm running statistics, which
    _AverageBuffers.aggregate_train then puts back after the momentum step.

    flwr's FedAvgM applies server momentum to every array. The BN variances drop sharply in the first
    rounds (1 -> ~0.3), momentum carries that drop on and pushes low-variance channels below zero, so
    the global model is evaluated with negative running_var: NaN logits, one predicted class
    (E8: NaN val/test loss in rounds 2-3 and 7-8 of every FedAvgM run, momentum 0.1 to 0.99)."""

    def aggregate_train(self, server_round, replies):
        arrays, metrics = super().aggregate_train(server_round, replies)
        self._averaged_buffers = ({} if arrays is None else
                                  {key: arrays[key] for key in self.buffer_keys if key in arrays})
        return arrays, metrics


class FedAvgMBN(_AverageBuffers, FedAvgM, _KeepAverage):
    """FedAvgM with BatchNorm running statistics averaged, not stepped (see _KeepAverage)."""


class FedAdamBN(_AverageBuffers, FedAdam):
    """FedAdam with BatchNorm running statistics averaged, not optimised (see _AverageBuffers)."""


class FedYogiBN(_AverageBuffers, FedYogi):
    """FedYogi with BatchNorm running statistics averaged, not optimised (see _AverageBuffers)."""


def build_strategy(cfg: dict, k: int, buffer_keys=(), **callbacks):
    """The aggregation strategy of run config 'strategy' (docs/04_aggregation_strategies.md),
    optionally wrapped in central differential privacy. 'fedbn' aggregates like 'fedavg'.
    `buffer_keys` are the BatchNorm running statistics, averaged by FedAvgM / FedAdam / FedYogi."""
    common = dict(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=k,
                  min_evaluate_nodes=k, min_available_nodes=k, **callbacks)
    noise = float(cfg["dp-noise-multiplier"])
    if noise > 0:
        # DP-FedAvg averages client updates with EQUAL weights (otherwise one big client would
        # dominate and the privacy analysis would not hold)
        common["weighted_by_key"] = "unit-weight"
    name = str(cfg["strategy"]).lower()
    if name in ("fedavg", "fedbn"):
        strategy = FedAvg(**common)
    elif name == "fedprox":
        strategy = FedProx(proximal_mu=float(cfg["proximal-mu"]), **common)
    elif name == "fedavgm":
        strategy = FedAvgMBN(server_momentum=float(cfg["server-momentum"]), buffer_keys=buffer_keys, **common)
    elif name == "fedadam":
        strategy = FedAdamBN(eta=float(cfg["server-lr"]), buffer_keys=buffer_keys, **common)
    elif name == "fedyogi":
        strategy = FedYogiBN(eta=float(cfg["server-lr"]), buffer_keys=buffer_keys, **common)
    elif name == "fedmedian":
        strategy = FedMedian(**common)
    elif name == "fedtrimmedavg":
        strategy = FedTrimmedAvg(beta=float(cfg["trim-beta"]), **common)
    elif name == "krum":
        strategy = Krum(num_malicious_nodes=int(cfg["num-malicious"]), **common)
    elif name == "qfedavg":
        # q-FedAvg estimates the Lipschitz constant as 1 / client_learning_rate
        strategy = QFedAvg(client_learning_rate=float(cfg["qfedavg-client-lr"]),
                           q=float(cfg["qfedavg-q"]), **common)
    else:
        raise ValueError(f"Unknown strategy '{name}'. Use one of: {', '.join(STRATEGIES)}")
    if noise > 0:
        strategy = DifferentialPrivacyServerSideFixedClipping(
            strategy, noise_multiplier=noise, clipping_norm=float(cfg["dp-clipping-norm"]),
            num_sampled_clients=k, accountant=build_accountant(strategy, cfg, k))
    return strategy


def build_accountant(strategy, cfg: dict, k: int):
    """Track the privacy budget (epsilon at delta = dp-delta) over the rounds.
    Flower's accountant only supports strategies that aggregate like FedAvg."""
    if not (isinstance(strategy, FedAvg) and type(strategy).aggregate_train is FedAvg.aggregate_train):
        print(f"[DP] No epsilon accounting for '{cfg['strategy']}' (FedAvg-style aggregation only). "
              "Noise is still added.")
        return None
    return RdpAccountant(PrivacyConfig(
        target_delta=float(cfg["dp-delta"]), population_size=k,
        neighboring_relation=NeighboringRelation.ADD_OR_REMOVE_ONE,
        sampling_method=SamplingMethod.NO_AMPLIFICATION))


def select_round(f1_by_round: list[float], patience: int) -> tuple[int, int]:
    """(best round, round at which early stopping would stop) - rounds are 1-based."""
    best, best_f1 = 1, -1.0
    for r, f1 in enumerate(f1_by_round, start=1):
        if f1 > best_f1:
            best, best_f1 = r, f1
        elif r - best >= patience:
            return best, r
    return best, len(f1_by_round)


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = run_config(context)
    pdir = str(cfg["partitions-dir"])
    if not pdir:
        raise ValueError("run config 'partitions-dir' is empty. Pass it with "
                         "--run-config \"partitions-dir='/abs/path/to/data/partitions/wisdm/<split>_K<K>/fold<f>'\"")
    info = meta(pdir)
    k = int(info["num_clients"])
    local_bn = uses_local_bn(cfg)
    set_seed(int(cfg["seed"]))
    model = build_model(cfg["model"])
    initial = ArrayRecord(shared_state(model))
    n_params = sum(p.numel() for p in model.parameters())
    shared_bytes = sum(v.numel() * v.element_size() for v in shared_state(model).values())
    bn_bytes = sum(v.numel() * v.element_size() for v in bn_state(model).values())

    train_log, eval_log, stash = [], [], {}

    def train_aggr(contents, _key) -> MetricRecord:
        recs = [c["metrics"] for c in contents]
        n = np.array([r["num-examples"] for r in recs], float)
        loss = float(np.dot(n, [r["train_loss"] for r in recs]) / n.sum())
        train_log.append({"train_loss": loss,
                          "per_client": {int(r["client"]): float(r["train_loss"]) for r in recs}})
        return MetricRecord({"train_loss": loss})

    def eval_aggr(contents, _key) -> MetricRecord:
        recs = sorted((c["metrics"] for c in contents), key=lambda r: int(r["client"]))
        entry, summary = {"clients": {}}, {}
        for p in PREFIXES:
            if f"{p}_cm" not in recs[0]:
                continue
            cm = np.sum([np.array(r[f"{p}_cm"]) for r in recs], axis=0)
            n = sum(int(r[f"{p}_n"]) for r in recs)
            entry[p] = {"cm": cm.tolist(), "loss": sum(float(r[f"{p}_loss_sum"]) for r in recs) / max(n, 1), "n": n}
            summary[f"{p}_f1"] = scores(cm)["f1_macro"]
            if f"{p}_cm_nonflat" in recs[0]:
                entry[p]["cm_nonflat"] = np.sum([np.array(r[f"{p}_cm_nonflat"]) for r in recs], axis=0).tolist()
        for r in recs:
            entry["clients"][int(r["client"])] = {
                "bn_signature": float(r["bn_signature"]),
                **{p: {"cm": list(r[f"{p}_cm"]), "users": list(r[f"{p}_users"]),
                       "user_correct": list(r[f"{p}_user_correct"]), "user_total": list(r[f"{p}_user_total"])}
                   for p in PREFIXES if f"{p}_cm" in r}}
        eval_log.append(entry)
        return MetricRecord(summary)

    def keep_arrays(server_round: int, arrays: ArrayRecord):
        stash[server_round] = {k_: v.clone() for k_, v in arrays.to_torch_state_dict().items()}
        return None

    buffers = [key for key in shared_state(model) if key.endswith(("running_mean", "running_var"))]
    strategy = build_strategy(cfg, k, buffer_keys=buffers, train_metrics_aggr_fn=train_aggr,
                              evaluate_metrics_aggr_fn=eval_aggr)
    t0 = time.time()
    rounds = int(cfg["num-server-rounds"])
    strategy.start(grid=grid, initial_arrays=initial, num_rounds=rounds,
                   train_config=ConfigRecord({"lr": float(cfg["learning-rate"])}),
                   evaluate_config=ConfigRecord({}), evaluate_fn=keep_arrays)
    seconds = time.time() - t0
    assert len(eval_log) == len(train_log) == rounds, (len(eval_log), len(train_log))

    history = []
    for r, (tr, ev) in enumerate(zip(train_log, eval_log), start=1):
        h = {"round": r, "train_loss": tr["train_loss"]}
        for p in PREFIXES:
            if p in ev:
                s = scores(ev[p]["cm"])
                h.update({f"{p}_loss": ev[p]["loss"], f"{p}_f1": s["f1_macro"], f"{p}_acc": s["accuracy"]})
                if "cm_nonflat" in ev[p]:
                    h[f"{p}_f1_nonflat"] = scores(ev[p]["cm_nonflat"])["f1_macro"]
        history.append(h)
    patience = int(cfg["patience"])
    best, stop = select_round([h["val_f1"] for h in history], patience)

    def evaluation_at(rnd: int, prefix: str, val_prefix: str) -> dict:
        ev = eval_log[rnd - 1]
        per_client, user_acc = {}, {}
        for cid, c in ev["clients"].items():
            per_client[cid] = {"val": scores(c[val_prefix]["cm"]), "test": scores(c[prefix]["cm"]),
                               "test_users": len(c[prefix]["users"]),
                               "val_users": len(c[val_prefix]["users"]),
                               "bn_signature": c["bn_signature"]}
            for u, ok, tot in zip(c[prefix]["users"], c[prefix]["user_correct"], c[prefix]["user_total"]):
                user_acc[int(u)] = ok / tot
        return {"round": rnd, "val": scores(ev[val_prefix]["cm"]), "test": scores(ev[prefix]["cm"]),
                "per_client": per_client, "test_per_user_accuracy": user_acc}

    selected = evaluation_at(best, "test", "val")

    def nonflat_summary(val_prefix: str, prefix: str, rnd: int) -> dict | None:
        """The E15 flat windows left out: scores at the selected round, and at the round selected on
        the non-flat validation macro-F1 (same early-stopping rule)."""
        if "cm_nonflat" not in eval_log[0][val_prefix]:
            return None
        nf_best, nf_stop = select_round([h[f"{val_prefix}_f1_nonflat"] for h in history], patience)
        at = {r_: {"val": scores(eval_log[r_ - 1][val_prefix]["cm_nonflat"]),
                   "test": scores(eval_log[r_ - 1][prefix]["cm_nonflat"])} for r_ in {rnd, nf_best}}
        return {"at_best": at[rnd], "selected": {"best_round": nf_best, "stop_round": nf_stop, **at[nf_best]},
                "windows": {"val": int(np.sum(eval_log[0][val_prefix]["cm_nonflat"])),
                            "test": int(np.sum(eval_log[0][prefix]["cm_nonflat"]))}}
    result = {
        "model": cfg["model"], "strategy": cfg["strategy"], "split": info["split"], "num_clients": k,
        "fold": info["fold"], "seed": int(cfg["seed"]), "best_round": best, "stop_round": stop,
        "rounds_run": rounds, "train_seconds": seconds, "params": n_params,
        "comm_mb_per_round": 2 * k * shared_bytes / 1e6,
        "comm_mb_per_round_fedbn_net": 2 * k * (shared_bytes - bn_bytes) / 1e6,
        "config": {key: cfg[key] for key in ("num-server-rounds", "local-epochs", "learning-rate",
                                             "batch-size", "clip", "patience")},
        "partition": {"jsd_mean": info["jsd_mean"], "jsd_max": info["jsd_max"],
                      "train_windows": [c["train_windows"] for c in info["clients"]],
                      "train_users": [len(c["train_users"]) for c in info["clients"]]},
        "val": selected["val"], "test": selected["test"], "per_client": selected["per_client"],
        "test_per_user_accuracy": selected["test_per_user_accuracy"], "history": history,
    }
    if (nf := nonflat_summary("val", "test", best)) is not None:
        result["nonflat"] = nf
    # Stage-2 settings: only recorded when they differ from plain FedAvg / FedBN, so the
    # results.json of existing experiments keep exactly their format
    stage2 = {key: cfg[key] for key in ("loss-weighting", "dp-noise-multiplier", "malicious-clients")
              if str(cfg[key]) not in ("none", "0.0", "0", "")}
    if cfg["strategy"] not in ("fedavg", "fedbn") or (local_bn and cfg["strategy"] != "fedbn") or stage2:
        result["local_bn"] = local_bn
        result["stage2"] = {key: cfg[key] for key in (
            "local-bn", "loss-weighting", "proximal-mu", "server-momentum", "server-lr", "trim-beta",
            "num-malicious", "qfedavg-q", "qfedavg-client-lr", "dp-noise-multiplier", "dp-clipping-norm",
            "dp-delta", "malicious-clients", "attack", "attack-inflate-examples")}
        if "variant" in info:
            result["partition"]["variant"] = info["variant"]
    if hasattr(strategy, "privacy_spent"):
        spent = strategy.privacy_spent()
        if spent is not None:
            result["privacy"] = {"epsilon": spent.epsilon, "delta": spent.delta}
    if local_bn:
        g_best, g_stop = select_round([h["gval_f1"] for h in history], patience)
        g = evaluation_at(g_best, "gtest", "gval")
        result["global_bn"] = {"best_round": g_best, "stop_round": g_stop, "val": g["val"], "test": g["test"],
                               "per_client": g["per_client"], "test_per_user_accuracy": g["test_per_user_accuracy"]}
        if (nf := nonflat_summary("gval", "gtest", g_best)) is not None:
            result["global_bn"]["nonflat"] = nf
        sigs = [c["bn_signature"] for c in selected["per_client"].values()]
        result["fedbn_check"] = {"bn_signatures": sigs, "distinct": len(set(np.round(sigs, 6))) == len(sigs)}

    save_dir = Path(str(cfg["save-dir"]))
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(stash[best], save_dir / "final_model.pt")
    if local_bn:  # the averaged-BN model at its own best round: the one result["global_bn"] reports
        torch.save(stash[g_best], save_dir / "final_model_global_bn.pt")
    tmp = save_dir / "results.json.tmp"
    tmp.write_text(json.dumps(result))
    tmp.replace(save_dir / "results.json")
    print(f"[{cfg['model']}-{cfg['strategy']} {info['split']}_K{k} fold{info['fold']} seed{cfg['seed']}] "
          f"best round {best} (stop {stop}): val F1 {result['val']['f1_macro']:.3f}, "
          f"test F1 {result['test']['f1_macro']:.3f}, acc {result['test']['accuracy']:.3f}, "
          f"{seconds:.0f}s", flush=True)

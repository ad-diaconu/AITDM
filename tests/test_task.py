"""fl_app/aitdm_fl/task.py (models, metrics, FedBN state helpers, local training) and the
naming / config helpers of experiments/run_seeds.py and summarize_fl.py."""

import numpy as np
import pytest
import torch
from aitdm_fl.task import (CLASSES, balanced_class_weights, bn_state, build_model, confusion, evaluate,
                           load_state, metrics, nonflat, normalise, scores, shared_state, train,
                           uses_local_bn)
from run_seeds import method_name, parse_overrides
from summarize_fl import equivalence, fedavg_reference, fedbn_reference, method_tag


@pytest.mark.parametrize("name", ["fcn", "lstm"])
def test_models_output_one_logit_per_class(name):
    out = build_model(name)(torch.zeros(4, 200, 3))
    assert out.shape == (4, len(CLASSES))


def test_scores_from_confusion_matrix():
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 0])
    s = metrics(y, pred)
    assert s["accuracy"] == pytest.approx(4 / 6)
    assert s["balanced_accuracy"] == pytest.approx((0.5 + 1 + 0.5) / 3)  # only the 3 classes present
    assert s == scores(confusion(y, pred))
    assert scores(np.zeros((6, 6)))["f1_macro"] == 0.0  # empty client: no crash


def test_fedbn_state_helpers():
    fcn = build_model("fcn")
    shared = shared_state(fcn)
    assert not any(k.endswith("num_batches_tracked") for k in shared)
    bn = bn_state(fcn)
    assert bn and all(".features." in f".{k}" for k in bn)  # only the BatchNorm layers
    assert bn_state(build_model("lstm")) == {}
    other = build_model("fcn")
    load_state(other, bn, partial=True)
    assert all(torch.equal(other.state_dict()[k], v) for k, v in bn.items())
    with pytest.raises(AssertionError):
        load_state(other, bn)  # a partial state needs partial=True


def test_local_bn_switch():
    assert uses_local_bn({"strategy": "fedbn", "local-bn": False})
    assert uses_local_bn({"strategy": "krum", "local-bn": True})
    assert not uses_local_bn({"strategy": "fedavg", "local-bn": "false"})


def test_training_is_reproducible_and_prox_is_a_no_op_at_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 200, 3)).astype(np.float32)
    y = rng.integers(0, 6, size=64)

    def run(**kw):
        torch.manual_seed(0)
        model = build_model("fcn")
        loss = train(model, x, y, epochs=1, lr=1e-3, batch_size=16, clip=1.0, seed=1,
                     device=torch.device("cpu"), **kw)
        return loss, shared_state(model)

    (l1, s1), (l2, s2) = run(), run(proximal_mu=0.0, class_weights=None)
    assert l1 == l2 and all(torch.equal(s1[k], s2[k]) for k in s1)
    l3, _ = run(proximal_mu=1.0)
    assert l3 != l1


def test_balanced_class_weights():
    w = balanced_class_weights(np.array([0, 0, 0, 1]))
    assert w[0] < w[1] and w[2] == 1.0  # absent classes keep weight 1


def test_method_names_and_fedavg_reference():
    assert method_name("fcn", "fedbn", False, "") == "fcn-fedbn"
    assert method_name("fcn", "krum", True, "signflip") == "fcn-krum-localbn-signflip"
    assert fedavg_reference("fcn-fedbn-e3", "fcn", "fedbn") == "fcn-fedavg-e3"
    assert fedavg_reference("fcn-krum-localbn-signflip", "fcn", "krum") == "fcn-fedavg-signflip"
    assert fedavg_reference("lstm-fedavg-r80", "lstm", "fedavg") is None


def test_fedbn_reference_and_tag():
    assert fedbn_reference("fcn-fedprox-localbn-e8", "fcn", "fedprox") == "fcn-fedbn-e8"
    assert fedbn_reference("fcn-fedyogi-e8", "fcn", "fedyogi") == "fcn-fedbn-e8"
    assert fedbn_reference("fcn-fedbn-e8", "fcn", "fedbn") is None
    assert fedbn_reference("fcn-fedavg-e8", "fcn", "fedavg") is None
    assert method_tag("fcn-fedprox-localbn-e8", "fcn", "fedprox") == "-e8"
    assert method_tag("fcn-fedavg", "fcn", "fedavg") == ""


def test_equivalence_uses_fold_means():
    b = {(f, s): 0.5 for f in range(5) for s in (1, 2, 3)}
    close = {(f, s): 0.5 + 0.001 * (f - 2) + 0.002 * (s - 2) for f, s in b}  # seeds average out
    eq = equivalence(close, b, margin=0.01)
    assert eq["folds"] == 5 and abs(eq["mean_diff"]) < 1e-12 and eq["reading"] == "equivalent"
    far = {(f, s): 0.5 + 0.03 * (f - 2) for f, s in b}  # mean 0 but wide spread over folds
    assert equivalence(far, b, margin=0.01)["reading"] == "inconclusive"
    better = {(f, s): 0.55 + 0.002 * (f - 2) for f, s in b}
    assert equivalence(better, b, margin=0.01)["reading"] == "different"
    assert equivalence({(0, 1): 0.5}, {(0, 1): 0.5}) is None


def test_nonflat_is_the_raw_window_mean_rule(tmp_path):
    """nonflat() on normalised windows = window-mean norm >= 1 m/s^2 on the raw ones (E15 rule)."""
    import json
    (tmp_path / "meta.json").write_text(json.dumps({"normalisation": {"mean": [0.1, 2.9, 0.5],
                                                                      "std": [6.0, 8.0, 4.8]}}))
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 3, (400, 200, 3)).astype(np.float32)
    raw[:200] += rng.uniform(-9.8, 9.8, (200, 1, 3)).astype(np.float32)  # gravity on half of them
    expected = np.linalg.norm(raw.mean(axis=-2, dtype=np.float64), axis=-1) >= 1.0
    assert 0 < expected.sum() < len(expected)
    assert np.array_equal(nonflat(normalise(raw, str(tmp_path)), str(tmp_path)), expected)


def test_evaluate_reports_the_nonflat_confusion_matrix():
    model = build_model("fcn").eval()
    x = np.random.default_rng(1).normal(size=(30, 200, 3)).astype(np.float32)
    y = np.arange(30) % len(CLASSES)
    keep = np.arange(30) % 3 > 0
    full = evaluate(model, x, y, np.zeros(30, int), "cpu")
    part = evaluate(model, x, y, np.zeros(30, int), "cpu", keep)
    assert "cm_nonflat" not in full and part["cm"] == full["cm"]
    assert sum(part["cm_nonflat"]) == keep.sum()
    pred_cm = confusion(y[keep], model(torch.from_numpy(x[keep])).argmax(1).numpy())
    assert part["cm_nonflat"] == pred_cm.reshape(-1).tolist()
    assert evaluate(model, x[:0], y[:0], y[:0], "cpu", keep[:0])["cm_nonflat"] == [0] * len(CLASSES) ** 2


def test_parse_overrides():
    cfg = parse_overrides("dp-noise-multiplier=1.0 malicious-clients='1,3' attack='noise'")
    assert cfg == {"dp-noise-multiplier": 1.0, "malicious-clients": "1,3", "attack": "noise"}
    with pytest.raises(SystemExit):
        parse_overrides("seed=3")  # set with --seeds
    with pytest.raises(SystemExit):
        parse_overrides("dp-noise-multipler=1.0")  # typo: would be ignored silently


def _train_reply(arrays: dict, n: int):
    from flwr.app import Array, ArrayRecord, Message, MetricRecord, RecordDict
    content = RecordDict({"arrays": ArrayRecord({k: Array(v) for k, v in arrays.items()}),
                          "metrics": MetricRecord({"num-examples": n})})
    return Message(content, dst_node_id=0, message_type="train")


def test_fedadam_and_fedyogi_average_bn_statistics(monkeypatch):
    """The server optimiser steps the weights; BN running stats take the weighted average."""
    from aitdm_fl.server_app import FedAdamBN, FedYogiBN
    from flwr.serverapp.strategy import FedAdam, FedYogi
    from flwr.supercore.task_identity import TaskIdentity

    for attr in ("_task_id", "_run_id", "_node_id"):  # a Message needs them outside a running app
        monkeypatch.setattr(TaskIdentity, attr, 1)
    f32 = np.float32
    current = {"w": np.zeros(3, f32), "bn.running_var": np.ones(3, f32)}
    replies = [({"w": np.full(3, 1.0, f32), "bn.running_var": np.full(3, 5.0, f32)}, 1),
               ({"w": np.full(3, 3.0, f32), "bn.running_var": np.full(3, 9.0, f32)}, 3)]

    def one_round(strategy):
        strategy.current_arrays = {k: v.copy() for k, v in current.items()}
        arrays, _ = strategy.aggregate_train(1, [_train_reply(a, n) for a, n in replies])
        return {k: arrays[k].numpy() for k in current}

    for plain_cls, fixed_cls in ((FedAdam, FedAdamBN), (FedYogi, FedYogiBN)):
        plain = one_round(plain_cls(eta=0.01))
        fixed = one_round(fixed_cls(eta=0.01, buffer_keys=["bn.running_var"]))
        assert plain["bn.running_var"].max() < 1.1                        # the bug: stuck near 1
        assert np.allclose(fixed["bn.running_var"], (5 * 1 + 9 * 3) / 4)  # weighted average
        assert np.array_equal(fixed["w"], plain["w"])                     # weights: unchanged step
        assert (fixed["w"] > 0).all() and (fixed["w"] < 0.1).all()


def test_fedavgm_averages_bn_statistics(monkeypatch):
    """Server momentum steps the weights; BN running stats take the weighted average every round,
    so they cannot overshoot below zero (E8: negative running_var -> NaN evaluation)."""
    from aitdm_fl.server_app import FedAvgMBN
    from flwr.app import Array, ArrayRecord
    from flwr.serverapp.strategy import FedAvgM
    from flwr.supercore.task_identity import TaskIdentity

    for attr in ("_task_id", "_run_id", "_node_id"):
        monkeypatch.setattr(TaskIdentity, attr, 1)
    f32 = np.float32
    rounds = [[({"w": np.full(3, 1.0, f32), "bn.running_var": np.full(3, 0.3, f32)}, 1)],   # 1 -> 0.3
              [({"w": np.full(3, 2.0, f32), "bn.running_var": np.full(3, 0.35, f32)}, 1)]]

    def run(strategy):
        strategy.current_arrays = ArrayRecord({"w": Array(np.zeros(3, f32)), "bn.running_var": Array(np.ones(3, f32))})
        for rnd, replies in enumerate(rounds, start=1):
            arrays, _ = strategy.aggregate_train(rnd, [_train_reply(a, n) for a, n in replies])
        return {k: arrays[k].numpy() for k in ("w", "bn.running_var")}, strategy.current_arrays

    plain, _ = run(FedAvgM(server_momentum=0.6))
    fixed, fixed_current = run(FedAvgMBN(server_momentum=0.6, buffer_keys=["bn.running_var"]))
    assert (plain["bn.running_var"] < 0).all()                  # the bug: 0.3 - (0.6 * 0.7 - 0.05) < 0
    assert np.allclose(fixed["bn.running_var"], 0.35)           # the clients' average
    assert np.allclose(fixed_current["bn.running_var"].numpy(), 0.35)  # and the next round starts from it
    assert np.array_equal(fixed["w"], plain["w"])               # weights: unchanged momentum step

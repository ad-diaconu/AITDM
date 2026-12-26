"""explainability/flat_window_scores.py: re-scoring saved models on flat / gravity windows (B7)."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from aitdm_fl.task import CLASSES, build_model, metrics, predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explainability"))
import flat_window_scores as fws  # noqa: E402

K = len(CLASSES)


def test_vectorised_scores_match_task_scores():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, K, 500), rng.integers(0, K, 500)
    y[y == 2] = 1  # a class without support: excluded from macro-F1, as in task.scores
    keep = rng.random((4, 500)) < 0.7
    cms = fws.confusions(y, pred, keep)
    for d in range(4):
        ref = metrics(y[keep[d]], pred[keep[d]])
        assert cms[d].tolist() == ref["confusion_matrix"]
        assert np.isclose(fws.macro_f1(cms[d]), ref["f1_macro"])
        assert np.allclose(fws.f1_per_class(cms[d]), [ref["per_class"][c]["f1"] for c in CLASSES])


def test_placebo_drops_as_many_windows_per_class_as_are_flat():
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(K), 20)
    flat = np.zeros_like(y, bool)
    flat[y == 5] = np.arange(20) < 18  # mostly flat, like LyingDown in fold 0
    flat[y == 3] = np.arange(20) < 5
    keep = fws.placebo_masks(y, flat, 50, rng)
    for c in range(K):
        assert ((~keep)[:, y == c].sum(1) == flat[y == c].sum()).all()
    assert len({row.tobytes() for row in keep}) > 1  # independent draws


def test_rescores_a_centralised_run(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    n = 60
    x = rng.normal(0, 1, (n, 200, 3)).astype(np.float32)
    x[:, :, 1] += 9.81
    x[:20] -= x[:20].mean(axis=1, keepdims=True)  # the first 20 windows lose gravity
    y = np.arange(n) % K
    np.savez(tmp_path / "windows.npz", x=x, y=y, user=np.arange(n) // 10, test0=np.arange(n), val0=np.arange(0))
    mean, std = x.reshape(-1, 3).mean(0), x.reshape(-1, 3).std(0)

    run = tmp_path / "wisdm" / "fcn" / "fold0" / "seed1"
    run.mkdir(parents=True)
    torch.manual_seed(0)
    model = build_model("fcn")
    torch.save(model.state_dict(), run / "model.pt")
    _, pred = predict(model.eval(), ((x - mean) / std).astype(np.float32), torch.device("cpu"))
    (run / "results.json").write_text(json.dumps({
        "model": "fcn", "fold": 0, "seed": 1, "normalisation": {"mean": mean.tolist(), "std": std.tolist()},
        "test": metrics(y, pred)}))

    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["x", str(run.parent.parent), "--windows", str(tmp_path / "windows.npz"),
                                      "--draws", "20", "--out", str(out)])
    fws.main()
    m = json.loads(out.read_text())["methods"]["wisdm/fcn"]
    assert m["checks"][0]["ok"]
    seed = m["per_seed"]["1"]
    assert (seed["windows"], seed["flat_windows"]) == (60, 20)
    assert sum(c["support"] for c in seed["gravity"]["per_class"].values()) == 40
    assert np.isclose(seed["all"]["f1_macro"], metrics(y, pred)["f1_macro"])
    assert seed["placebo"]["per_class_recall"]["LyingDown"]["mean"] >= 0
    assert set(m["user_level"]["LyingDown"]) <= {"flat", "gravity", "mixed"}


def test_fedbn_scores_the_global_bn_model_when_saved(tmp_path):
    result = {"split": "s2", "best_round": 2, "global_bn": {"test": {"f1_macro": 0.4}},
              "history": [{"gtest_f1": 0.1}, {"gtest_f1": 0.2}]}
    (tmp_path / "final_model.pt").write_bytes(b"")
    w = fws.weights_of(tmp_path, result)
    assert w.name == "final_model.pt" and fws.stored_f1(result, "test", w) == (0.2, "history[best_round].gtest_f1")
    (tmp_path / "final_model_global_bn.pt").write_bytes(b"")
    w = fws.weights_of(tmp_path, result)
    assert w.name == "final_model_global_bn.pt" and fws.stored_f1(result, "test", w)[0] == 0.4
    fedavg = {"split": "s2", "best_round": 1, "history": [{"test_f1": 0.3}]}
    assert fws.weights_of(tmp_path, fedavg).name == "final_model.pt"


def test_placebo_stays_inside_each_fold_and_class():
    rng = np.random.default_rng(3)
    fold = np.repeat([0, 1], 30)
    y = np.tile(np.repeat([3, 5], 15), 2)
    flat = (fold == 0) & (y == 5)  # all flat windows of class 5 sit in fold 0
    keep = fws.placebo_masks(fold * K + y, flat, 40, rng)
    assert (~keep[:, (fold == 0) & (y == 5)]).all()  # fold 0's class 5 is all flat: all removed
    assert keep[:, ~((fold == 0) & (y == 5))].all()  # nothing removed anywhere else


def test_user_level_groups_users_by_flatness():
    users = {1: {"LyingDown": {"windows": 10, "flat": 10, "recall": 0.0, "fold": 0}},
             2: {"LyingDown": {"windows": 8, "flat": 0, "recall": 0.5, "fold": 1}},
             3: {"LyingDown": {"windows": 6, "flat": 0, "recall": 0.3, "fold": 2},
                 "Sitting": {"windows": 4, "flat": 2, "recall": 1.0, "fold": 2}}}
    out = fws.user_level(users)
    assert out["flat"]["users"] == 1 and out["flat"]["mean_recall"] == 0.0
    assert out["gravity"]["users"] == 2 and np.isclose(out["gravity"]["mean_recall"], 0.4)
    assert fws.user_level(users, "Sitting")["mixed"]["users"] == 1

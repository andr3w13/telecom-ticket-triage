import json
from pathlib import Path

import pytest

from triage.classification.analysis import benchmark_latency, evaluate_hierarchical, run_error_analysis_for_config
from triage.classification.data import load_splits
from triage.classification.evaluate import compute_metrics, expected_calibration_error, summarize_metrics
from triage.classification.predictor import ClassificationModule, TextClassifier, sub_intent_from_proba
from triage.classification.train import train_baseline, train_from_config
from triage.utils import load_config

FIXTURE = str(Path(__file__).parent / "fixtures" / "classification_sample.jsonl")
METRICS_KEYS = {"task", "model", "config", "seed", "git_commit", "split", "metrics", "labels", "confusion_matrix"}


# Tiny fixture -> sklearn warns about "too many classes"; matplotlib may be absent locally.
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _cfg(name: str, tmp_path: Path) -> dict:
    cfg = load_config(f"models/{name}")
    cfg.update({
        "data_path": FIXTURE,
        "output_dir": str(tmp_path / "models" / name),
        "metrics_path": str(tmp_path / "metrics" / f"{name}.json"),
        "figures_dir": str(tmp_path / "figures"),
        "errors_dir": str(tmp_path / "errors"),
        "C_grid": [1.0, 10.0],
    })
    return cfg


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("clf")
    reports = {name: train_baseline(_cfg(name, tmp_path)) for name in
               ["intent_baseline", "intent_baseline_svm", "sub_intent_baseline"]}
    return tmp_path, reports


def test_fixture_covers_all_splits():
    splits = load_splits({"data_path": FIXTURE})
    assert all(len(splits[s]) > 0 for s in ("train", "val", "test"))


def test_metrics_file_follows_contract(trained):
    tmp_path, reports = trained
    for name in reports:
        data = json.loads((tmp_path / "metrics" / f"{name}.json").read_text(encoding="utf-8"))
        assert METRICS_KEYS <= set(data)
        assert data["split"] == "test"
        assert 0.0 <= data["metrics"]["macro_f1"] <= 1.0
        assert set(data["metrics"]["per_class"]) == set(data["labels"])
        assert len(data["confusion_matrix"]) == len(data["labels"])
        assert data["val_metrics"]["macro_f1"] >= 0.0
        assert data["model_selection"]["best_C"] in (1.0, 10.0)


def test_error_analysis_artifacts(trained):
    tmp_path, _ = trained
    assert (tmp_path / "errors" / "intent_baseline_errors.csv").exists()
    assert (tmp_path / "errors" / "intent_baseline_per_class.csv").exists()
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    assert (tmp_path / "figures" / "cm_intent_baseline.png").exists()


@pytest.mark.parametrize("name", ["intent_baseline", "intent_baseline_svm"])
def test_text_classifier_predict(trained, name):
    tmp_path, _ = trained
    clf = TextClassifier.load(str(tmp_path / "models" / name))
    pred = clf.predict("my phone was stolen, block my sim", context=[{"speaker": "agent", "text": "Hi"}])
    assert pred["label"] in clf.labels
    assert 0.0 <= pred["confidence"] <= 1.0
    batch = clf.predict_batch(["no signal", "refund please"], [None, None])
    assert len(batch) == 2
    proba = clf.predict_proba("no signal")
    assert abs(sum(proba.values()) - 1.0) < 1e-6
    assert clf.predict_batch([]) == []


def test_sub_intent_restricted_to_intent():
    proba = {"mobile_data/slow_speed": 0.2, "mobile_data/no_internet": 0.1, "billing/refund": 0.7}
    assert sub_intent_from_proba(proba)["label"] == "refund"
    res = sub_intent_from_proba(proba, "mobile_data")
    assert res["label"] == "slow_speed"
    assert res["full_label"] == "mobile_data/slow_speed"
    assert abs(res["confidence"] - 2 / 3) < 1e-6
    # Unknown intent -> fallback to global argmax.
    assert sub_intent_from_proba(proba, "roaming")["label"] == "refund"


def test_classification_module_and_hierarchy(trained):
    tmp_path, _ = trained
    intent_dir = str(tmp_path / "models" / "intent_baseline")
    sub_dir = str(tmp_path / "models" / "sub_intent_baseline")
    module = ClassificationModule.load({"intent_model_dir": intent_dir, "sub_intent_model_dir": sub_dir})
    out = module.predict("my internet is very slow on my iphone")
    assert set(out) == {"intent", "sub_intent"}
    assert "/" not in out["sub_intent"]["label"]

    records = load_splits({"data_path": FIXTURE})["test"]
    res = evaluate_hierarchical(intent_dir, sub_dir, records)
    assert res["n"] == len(records)
    assert set(res["sub_intent_macro_f1"]) == {"flat", "restricted_pred_intent", "restricted_gold_intent"}


def test_rerun_error_analysis_and_latency(trained):
    tmp_path, _ = trained
    cfg = _cfg("intent_baseline", tmp_path)
    res = run_error_analysis_for_config(cfg, split="val")
    assert Path(res["errors_csv"]).exists()

    out = tmp_path / "metrics" / "latency_intent_baseline.json"
    lat = benchmark_latency(cfg["output_dir"], ["no signal at home", "refund"], n_runs=10, warmup=2,
                            output_path=str(out))
    assert lat["p50_ms"] <= lat["p95_ms"]
    assert out.exists()


def test_summary_skips_non_classification_files(trained):
    tmp_path, _ = trained
    rows = summarize_metrics(tmp_path / "metrics")
    assert {r["file"] for r in rows} == {"intent_baseline.json", "intent_baseline_svm.json", "sub_intent_baseline.json"}


def test_compute_metrics_and_ece():
    res = compute_metrics(["a", "a", "b"], ["a", "b", "b"], [0.9, 0.6, 0.8], train_labels=["a"])
    assert res["labels"] == ["a", "b"]
    assert res["confusion_matrix"] == [[1, 1], [0, 1]]
    assert res["metrics"]["unseen_labels"] == ["b"]
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0.0
    assert expected_calibration_error([1.0], [False]) == 1.0


def test_wrong_model_type_rejected(tmp_path):
    cfg = _cfg("intent_transformer", tmp_path)
    with pytest.raises(ValueError):
        train_baseline(cfg)
    cfg = _cfg("intent_baseline", tmp_path)
    cfg["model_type"] = "unknown"
    with pytest.raises(ValueError):
        train_from_config(cfg)


def test_model_configs_are_consistent():
    for name in ["intent_baseline", "intent_baseline_svm", "sub_intent_baseline", "sub_intent_baseline_svm",
                 "intent_transformer", "sub_intent_transformer"]:
        cfg = load_config(f"models/{name}")
        for key in ["task", "label_field", "model_type", "model_name", "use_context", "seed",
                    "data_dir", "output_dir", "metrics_path"]:
            assert key in cfg, (name, key)
        assert cfg["seed"] == 42
        assert Path(cfg["metrics_path"]).stem == name

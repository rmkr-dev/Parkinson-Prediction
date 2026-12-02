import importlib.util
import sys
import types

import pytest

from src import utils


class _FakePredictions:
    def __init__(self, columns, rows):
        self.columns = columns
        self._rows = rows
        self.selected_exprs = None

    def selectExpr(self, *exprs):
        self.selected_exprs = exprs
        return self

    def toPandas(self):
        return self._rows


class _FakeModel:
    def __init__(self, predictions):
        self._predictions = predictions

    def transform(self, _df):
        return self._predictions


def test_load_config_from_repo_root_and_arbitrary_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = utils.load_config()
    assert cfg["spark"]["app_name"] == "ParkinsonsPrediction"
    assert cfg["data"]["target_column"] == "status"
    assert "lr" in cfg["pipeline"]["models_to_run"]


def test_load_config_explicit_path(tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text("spark:\n  app_name: CustomApp\n", encoding="utf-8")
    cfg = utils.load_config(custom)
    assert cfg["spark"]["app_name"] == "CustomApp"


def test_resolve_label_column_prefers_label_over_trailing_features():
    assert utils.resolve_label_column(["label", "features", "prediction"]) == "label"
    assert utils.resolve_label_column(["status", "features", "prediction"]) == "status"
    assert (
        utils.resolve_label_column(
            ["features", "label", "prediction"], label_col="label"
        )
        == "label"
    )


def test_resolve_label_column_rejects_missing_or_unsafe_names():
    with pytest.raises(ValueError, match="not found"):
        utils.resolve_label_column(["label", "features"], label_col="missing")

    with pytest.raises(ValueError, match="Unsafe"):
        utils.resolve_label_column(["label", "bad;col"], label_col="bad;col")

    with pytest.raises(ValueError, match="no columns"):
        utils.resolve_label_column([])


def test_spark_confusion_matrix_invokes_select_expr_with_resolved_label(monkeypatch):
    captured = {}

    def fake_confusion_matrix(y_true, y_pred):
        captured["y_true"] = y_true
        captured["y_pred"] = y_pred
        return [[2, 0], [1, 1]]

    fake_sklearn = types.ModuleType("sklearn")
    fake_metrics = types.ModuleType("sklearn.metrics")
    fake_metrics.confusion_matrix = fake_confusion_matrix
    monkeypatch.setitem(sys.modules, "sklearn", fake_sklearn)
    monkeypatch.setitem(sys.modules, "sklearn.metrics", fake_metrics)

    rows = {"status": [0, 1, 1, 0], "prediction": [0, 1, 0, 0]}
    preds = _FakePredictions(["label", "features", "prediction"], rows)
    cm, pdf = utils.spark_confusion_matrix(_FakeModel(preds), object())

    assert preds.selected_exprs == (
        "cast(label as int) as status",
        "cast(prediction as int) as prediction",
    )
    assert captured == {"y_true": [0, 1, 1, 0], "y_pred": [0, 1, 0, 0]}
    assert pdf == rows
    assert cm == [[2, 0], [1, 1]]


def test_spark_confusion_matrix_uses_label_even_when_features_is_last():
    if importlib.util.find_spec("sklearn") is None:
        pytest.skip("scikit-learn not installed in local test environment")

    rows = {"status": [0, 1, 1, 0], "prediction": [0, 1, 0, 0]}
    preds = _FakePredictions(["label", "features", "prediction"], rows)
    model = _FakeModel(preds)

    cm, pdf = utils.spark_confusion_matrix(model, object())

    assert preds.selected_exprs == (
        "cast(label as int) as status",
        "cast(prediction as int) as prediction",
    )
    assert pdf == rows
    assert cm.tolist() == [[2, 0], [1, 1]]


def test_init_spark_session_raises_clear_error_without_pyspark(monkeypatch):
    monkeypatch.setattr(utils, "SparkSession", None)
    with pytest.raises(ImportError, match="pyspark is required"):
        utils.init_spark_session()

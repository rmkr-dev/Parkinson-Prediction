from pathlib import Path
import re

import yaml

try:
    from pyspark.sql import SparkSession
except ImportError:  # pragma: no cover - optional outside Spark environments
    SparkSession = None

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
)
_COLUMN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_config(path=None):
    """Loads configuration from the YAML file."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_label_column(columns, label_col=None):
    """Resolves the target label column name for evaluation."""
    if label_col is not None:
        if label_col not in columns:
            raise ValueError(
                f"Label column {label_col!r} not found in DataFrame columns"
            )
        resolved = label_col
    elif "label" in columns:
        resolved = "label"
    elif "status" in columns:
        resolved = "status"
    elif columns:
        resolved = columns[-1]
    else:
        raise ValueError("DataFrame has no columns to resolve label column")

    if not _COLUMN_NAME_RE.match(resolved):
        raise ValueError(f"Unsafe label column name: {resolved!r}")
    return resolved


def spark_confusion_matrix(model, spark_df, label_col=None):
    """
    Evaluates a Spark ML model on a Spark DataFrame and returns the confusion matrix
    along with a Pandas DataFrame containing actual (`status`) and predicted labels.
    """
    from sklearn.metrics import confusion_matrix

    predictions = model.transform(spark_df)
    target_col = resolve_label_column(predictions.columns, label_col=label_col)

    pdf = predictions.selectExpr(
        f"cast({target_col} as int) as status",
        "cast(prediction as int) as prediction",
    ).toPandas()

    cm = confusion_matrix(pdf["status"], pdf["prediction"])
    return cm, pdf


def init_spark_session(app_name="DefaultPySparkApp", master="yarn", log_level="WARN"):
    """Initializes and configures the SparkSession."""
    if SparkSession is None:
        raise ImportError(
            "pyspark is required to initialize a SparkSession; run inside a Spark environment."
        )
    spark = SparkSession.builder.appName(app_name).master(master).getOrCreate()

    spark.sparkContext.setLogLevel(log_level)
    return spark

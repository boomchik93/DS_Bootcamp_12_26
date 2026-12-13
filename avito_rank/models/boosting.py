import lightgbm as lgb
import numpy as np

from ..features.text import feature_columns
from ..metrics import RankingMetric


def fit_model(train, frame_features, recipe):
    columns = feature_columns(frame_features, recipe["history"], recipe["text"])
    metric = RankingMetric(train)
    ideal = metric.ideal[metric.groups]
    active = ideal > 0
    labels = train["target"].to_numpy()
    base_params = {
        "n_estimators": recipe["trees"],
        "learning_rate": 0.045,
        "num_leaves": recipe["leaves"],
        "min_child_samples": 100,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "max_bin": 127,
        "verbosity": -1,
        "n_jobs": 4,
        "random_state": 42,
    }
    fit_rows = active if recipe["active_only"] else slice(None)
    fit_features = frame_features.loc[fit_rows, columns]
    if recipe["kind"] == "ranker":
        group_sizes = train.loc[fit_rows].groupby("search_id", sort=False).size().to_numpy()
        model = lgb.LGBMRanker(
            objective="lambdarank",
            label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=13,
            **base_params,
        )
        model.fit(fit_features, labels[fit_rows], group=group_sizes)
    else:
        normalized = np.divide(labels, ideal, out=np.zeros(len(labels)), where=active)
        response = labels if recipe["kind"] == "raw" else normalized
        objective = "cross_entropy" if recipe["kind"] == "cross_entropy" else "regression"
        model = lgb.LGBMRegressor(objective=objective, **base_params)
        model.fit(fit_features, response[fit_rows])
    return model, columns

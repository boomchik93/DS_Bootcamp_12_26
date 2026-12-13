import numpy as np
import torch
from catboost import CatBoost
from torch import nn

from ..features.text import feature_columns
from ..metrics import RankingMetric
from .boosting import fit_model

DROP = [
    "item_view_recency",
    "category_view_recency",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "location_share",
    "location_pctr_gap",
    "age_relative",
    "user_logcat_median_view_price_7d",
    "price_ending",
]
LOG_COLUMNS = [
    "age",
    "nearest_age",
    "user_views_7d",
    "user_logcat_views_7d",
    "user_item_views_7d",
    "prior_minutes",
    "prior_count",
    "same_title",
    "same_price",
    "title_upper",
    "title_digits",
    "title_latin",
    "title_punctuation",
    "query_word_count",
    "query_len",
    "title_word_count",
    "title_len",
]


def neural_features(features):
    inputs = features.loc[:, :"personal_distance"].drop(columns=DROP)
    for column in LOG_COLUMNS:
        inputs[column] = np.log1p(inputs[column].clip(lower=0))
    return inputs


def normalized_inputs(train_features, variants):
    train = neural_features(train_features)
    mean = train.mean()
    scale = train.std().clip(lower=0.02)

    def normalize(frame):
        values = ((frame - mean) / scale).clip(-4, 4).fillna(0)
        return torch.tensor(values.to_numpy(), dtype=torch.float32)

    return normalize(train), [normalize(neural_features(f)) for f in variants]


def neural_scores(train, inputs, variants, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(inputs.shape[1], 96),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(48, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.02)
    metric = RankingMetric(train)
    target = torch.tensor(metric.labels / metric.ideal[metric.groups], dtype=torch.float32)
    sizes = torch.tensor(np.bincount(metric.groups))
    starts = torch.tensor(metric.starts)
    predictions = [[] for _ in variants]
    for epoch in range(1, 11):
        net.train()
        for batch in torch.randperm(len(sizes)).split(192):
            positions = torch.arange(sizes[batch].max())
            padding = positions[None, :] >= sizes[batch, None]
            rows = (starts[batch, None] + positions[None, :]).masked_fill(padding, 0)
            logits = net(inputs[rows]).squeeze(-1).masked_fill(padding, -1000)
            gains = target[rows].masked_fill(padding, 0)
            loss = -(logits.log_softmax(1) * gains).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch >= 4:
            net.eval()
            with torch.no_grad():
                for values, checkpoints in zip(variants, predictions):
                    scores = torch.cat([net(batch) for batch in values.split(16384)])
                    checkpoints.append(scores.flatten().numpy())
    return [np.mean(checkpoints, axis=0) for checkpoints in predictions]


def predict(train, features, variants, recipe):
    parts = []
    for component in recipe["components"]:
        model, columns = fit_model(train, features, component)
        parts.append([model.predict(frame[columns]) for frame in variants])
    columns = feature_columns(features, "robust", "rich")
    metric = RankingMetric(train)
    gains = metric.labels / metric.ideal[metric.groups]
    cat = CatBoost(recipe["catboost"])
    cat.fit(features[columns], gains)
    cat_scores = [
        cat.predict(frame[columns], prediction_type="RawFormulaVal") for frame in variants
    ]
    torch.set_num_threads(3)
    inputs, validation = normalized_inputs(features, variants)
    networks = [neural_scores(train, inputs, validation, seed) for seed in recipe["seeds"]]
    scores = []
    for index, (normalized, raw) in enumerate(zip(*parts)):
        trees = np.log(np.maximum(2 * normalized + raw, 0.001))
        neural = np.mean([network[index] for network in networks], axis=0)
        weight = recipe["neural_weight"]
        combined = weight * neural + (1 - weight) * trees
        cat_weight = recipe["cat_weight"]
        scores.append((1 - cat_weight) * combined + cat_weight * cat_scores[index])
    return scores

import numpy as np
import pandas as pd


def thin_history(
    frame_features,
    groups,
    seed=42,
    *,
    count_fraction=0.30,
    drop_history=0.07,
    drop_item=0.60,
    drop_category=0.10,
):
    """Perturb a validation copy to approximate reduced coverage late in test."""
    stressed = frame_features.copy()
    rng = np.random.default_rng(seed)
    group_codes, group_keys = pd.factorize(groups, sort=False)
    history_expires = rng.random(len(group_keys))[group_codes] < drop_history
    item_expires = rng.random(len(stressed)) < drop_item
    category_expires = history_expires | (rng.random(len(stressed)) < drop_category)
    for column in ("user_views_7d", "user_logcat_views_7d"):
        stressed[column] = np.ceil(stressed[column] * count_fraction)
    for column in ("user_item_views_7d", "seen_item"):
        stressed.loc[history_expires | item_expires, column] = 0
    for column in (
        "user_logcat_views_7d",
        "seen_category",
        "user_logcat_view_share_7d",
    ):
        stressed.loc[category_expires, column] = 0
    for column in (
        "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
        "history_price_rank",
        "user_logcat_hours_since_view",
        "category_view_recency",
    ):
        stressed.loc[category_expires, column] = np.nan
    stressed.loc[
        history_expires | item_expires,
        ["user_item_hours_since_view", "item_view_recency"],
    ] = np.nan
    stressed.loc[history_expires, ["user_history_present", "user_views_7d"]] = 0
    return stressed

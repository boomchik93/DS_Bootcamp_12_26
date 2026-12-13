"""Print the first improved and regressed day-4 searches as Markdown."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito_rank import ndcg
from avito_rank.ensemble import blend_r5


def markdown(text, limit):
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("&", "&amp;").replace("<", "&lt;").replace("|", "&#124;")


def annotate(rows, score, label):
    order = rows.sort_values([score, "item_id"], ascending=[False, True])
    ranks = pd.Series(np.arange(1, len(order) + 1), index=order.index)
    rows[f"rank_{label}"] = ranks
    rows[f"dcg_{label}"] = (rows.target / np.log2(ranks + 1)).where(ranks <= 10, 0)


def dcg_terms(rows, label, total):
    ranked = rows.loc[rows[f"dcg_{label}"] > 0].sort_values(f"rank_{label}")
    terms = " + ".join(
        f"{target}/log₂({rank + 1})" for target, rank in zip(ranked.target, ranked[f"rank_{label}"])
    )
    return f"{terms or '0'} = {total:.6f}"


def print_candidates(rows):
    print("| Заголовок | Цена | pCTR | Метка | Место R4 | Место R5 | DCG R4 | DCG R5 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows.sort_values("rank_r4").itertuples():
        print(
            f"| {markdown(row.title, 64)} | {row.price:g} | {row.pctr:.5f} | {row.target} "
            f"| {row.rank_r4} | {row.rank_r5} | {row.dcg_r4:.6f} | {row.dcg_r5:.6f} |"
        )


def print_example(rows, metrics, sign):
    search_id = rows.search_id.iloc[0]
    query = markdown(rows["query"].iloc[0], 120)
    annotate(rows, "score", "r4")
    annotate(rows, "r5", "r5")
    annotate(rows, "target", "ideal")
    ideal = rows.dcg_ideal.sum()
    print(f"## {sign} на запросе «{query}»\n")
    print(f"Выдача `{search_id}`, {len(rows)} кандидатов.\n")
    show = (rows.rank_r4 <= 10) | (rows.rank_r5 <= 10) | (rows.target > 0)
    print_candidates(rows.loc[show])
    remaining = rows.loc[~show]
    if not remaining.empty:
        print(
            "\n<details>\n"
            f"<summary>Остальные объявления ({len(remaining)}) с нулевым вкладом</summary>\n"
        )
        print_candidates(remaining)
        print("\n</details>")

    print(f"\nИдеальный порядок. IDCG@10 = {dcg_terms(rows, 'ideal', ideal)}.\n")
    for label, official in zip(("r4", "r5"), metrics):
        dcg = rows[f"dcg_{label}"].sum()
        ndcg_at_10 = dcg / ideal
        np.testing.assert_allclose(ndcg_at_10, official, rtol=0, atol=1e-12)
        print(
            f"- **{label.upper()}**. DCG@10 = {dcg_terms(rows, label, dcg)}. "
            f"NDCG@10 = {dcg:.6f} / {ideal:.6f} = **{ndcg_at_10:.6f}**."
        )
    print(f"\nРазность R5 и R4 равна **{metrics[1] - metrics[0]:+.6f}**.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    cache = parser.parse_args().cache
    rows = pd.read_pickle(cache / "d4.pkl")
    keys = ["search_id", "item_id"]
    if (
        not rows.day.eq(4).all()
        or rows.duplicated(keys).any()
        or not rows[keys].equals(rows[keys].sort_values(keys))
    ):
        raise ValueError("Expected unique day-4 rows sorted by search_id and item_id")
    control = np.load(cache / "control-4.npy")
    char = np.load(cache / "early-4.npy")
    if control.shape != (len(rows),) or char.shape != (len(rows),):
        raise ValueError("Expected one score per day-4 row")
    rows["r5"] = blend_r5(rows.score, control, char)
    r4, r5 = ndcg(rows, rows.score), ndcg(rows, rows.r5)
    delta = r5 - r4
    print("# Две выдачи с валидации дня 4\n")
    print(
        "Правило отбора. Среди выдач с действием берём первый по строковому "
        "`search_id` случай с приростом NDCG@10 более 10⁻¹² и первый случай с падением "
        "более 10⁻¹². Порядок при равных скорах задаёт `item_id`.\n"
    )
    print(
        f"На всех {len(r4):,} выдачах с действиями ".replace(",", " ") + "средний NDCG@10 равен "
        f"{r4.mean():.6f} у R4 и {r5.mean():.6f} у R5. "
        "По каждой выбранной выдаче расчёт сверяется с функцией `avito_rank.ndcg`."
    )
    for matches, sign in ((delta > 1e-12, "Улучшение"), (delta < -1e-12, "Ухудшение")):
        search_id = delta[matches].index[0]
        print()
        print_example(
            rows.loc[rows.search_id == search_id].copy(),
            (r4[search_id], r5[search_id]),
            sign,
        )


if __name__ == "__main__":
    main()

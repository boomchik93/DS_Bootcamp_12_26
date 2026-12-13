"""Generate the README charts from versioned result tables. No model training."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
NAVY, MUTED, GRID = "#102941", "#455f75", "#dce6ed"
TEAL, BLUE, ORANGE = "#007b6d", "#315cb6", "#bd5428"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)


def number(x, fmt=".6f"):
    return format(x, fmt).replace(".", ",").replace("-", "−")


def canvas(title, note, height, left=0.27):
    fig = plt.figure(figsize=(11.5, height), facecolor="white")
    fig.text(0.035, 1 - 0.42 / height, title, weight="bold", size=19)
    fig.text(0.035, 1 - 0.76 / height, note, color=MUTED, size=12)
    ax = fig.add_axes([left, 0.5 / height, 0.82 - left, 1 - 1.54 / height])
    ax.tick_params(length=0, pad=10, labelcolor=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=1)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=165)
    plt.close(fig)


def performance():
    history = pd.read_csv(ROOT / "docs/history.csv").set_index("model")
    labels = [
        "pCTR",
        "Слова + pCTR",
        "R1 · регрессия",
        "R2 · два LightGBM",
        "R3 · тип действия",
        "Гибрид",
        "R4 · half25",
        "R5 · символы",
    ]
    fig, ax = canvas(
        "Как менялось качество ранжирования",
        "NDCG@10 на дне 4   /   6 397 выдач с действием   /   выше — лучше",
        5.65,
        0.235,
    )
    ax.set(xlim=(0.26, 0.312), ylim=(7.55, -0.55), yticks=range(8), yticklabels=labels)
    ticks = np.arange(0.26, 0.311, 0.01)
    ax.set_xticks(ticks, [number(v, ".2f") for v in ticks])
    for i, v in enumerate(history.day4):
        color = TEAL if i == 6 else BLUE if i == 7 else MUTED
        ax.hlines(i, 0.26, v, color=color, alpha=0.4, lw=2.5)
        ax.scatter(v, i, s=93, color=color, zorder=3)
        ax.text(
            1.035,
            i,
            number(v),
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            weight="bold",
        )
    save(fig, "progress")


def positions():
    source = (ROOT / "experiments/round4/diagnostics.md").read_text()
    values = [
        int(row.split("|")[3])
        for row in source.splitlines()
        if row.startswith(("| Позиция ", "| Позиции ", "| Ниже 20 "))
    ]
    assert len(values) == 6 and sum(values) == 6397
    fig, ax = canvas(
        "Где оказалось первое объявление с действием",
        "half25 на дне 4   /   доля выдач по позиции   /   оранжевым отмечены промахи",
        4.55,
        0.17,
    )
    ax.set(
        xlim=(0, 32),
        ylim=(5.6, -0.6),
        yticks=range(6),
        yticklabels=["1 место", "2–5", "6–10", "11–15", "16–20", "Ниже 20"],
    )
    ax.set_xticks([0, 10, 20, 30], ["0", "10%", "20%", "30%"])
    ax.axhline(2.5, color=MUTED, linestyle="--", linewidth=0.9)
    for i, n in enumerate(values):
        color = TEAL if i < 3 else ORANGE
        ax.barh(i, 100 * n / sum(values), color=color, height=0.57)
        ax.text(
            1.03,
            i,
            number(100 * n / sum(values), ".1f") + " %",
            transform=ax.get_yaxis_transform(),
            va="center",
            weight="bold",
            color=color,
        )
    save(fig, "positions")


def effects():
    src = pd.read_csv(ROOT / "experiments/round5/results.csv")
    rows = src[(src.day == 4) & ~src.stress].set_index("model")
    names = {
        "control_0.2_char": "Attention + символы",
        "lambda_0.4": "LambdaLoss · seed 42",
        "e5_1.0": "E5-small",
        "early_0.5": "Символьная сеть",
        "approx_0.2": "ApproxNDCG",
        "hard_0.25": "Сложные примеры",
        "lambda123_0.4": "LambdaLoss · seed 123",
    }
    fig, ax = canvas(
        "Что изменилось по сравнению с half25",
        "Разница NDCG@10 на дне 4   /   отрезки — 95%-е интервалы парного бутстрэпа",
        5.2,
        0.285,
    )
    ax.set(
        xlim=(-0.0055, 0.0035),
        ylim=(len(names) - 0.45, -0.55),
        yticks=range(len(names)),
        yticklabels=list(names.values()),
    )
    ticks = [-0.004, -0.002, 0, 0.002]
    ax.set_xticks(ticks, [number(t, "+.3f") if t else "0" for t in ticks])
    ax.axvline(0, color=NAVY, lw=1.5)
    for i, key in enumerate(names):
        r = rows.loc[key]
        color = TEAL if r.low > 0 else ORANGE if r.high < 0 else MUTED
        ax.hlines(i, r.low, r.high, color=color, lw=2.2)
        ax.scatter(r.delta, i, s=84, color=color, zorder=3)
        ax.text(
            1.03,
            i,
            number(r.delta, "+.6f"),
            transform=ax.get_yaxis_transform(),
            color=color,
            va="center",
            weight="bold",
        )
    save(fig, "effects")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    performance()
    positions()
    effects()

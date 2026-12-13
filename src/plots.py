"""Графики для ноутбука. Все числа поступают из расчётов."""

import matplotlib.pyplot as plt
import numpy as np

TEAL, BLUE, ORANGE, GRAY = "#007C70", "#355A89", "#B8491F", "#738393"
NAMES = {"final": "T по приросту", "baseline": "CatBoost", "response": "Только по p1",
         "random": "Случайно"}
BLOCKS = {"visits": "Визиты и ритм", "monetary": "Средний чек", "card": "Карта", "age": "Возраст"}


def _show(ax, title, xlabel, legend=True):
    ax.set(xlabel=xlabel, ylabel="")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_title(title, color="#122F40", loc="left", weight="bold", pad=32 if legend else 14)
    if legend:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=4, frameon=False, fontsize=9)
    plt.show()


def _bars(table, colors, title, xlabel, digits=1):
    height = 1.8 + 0.2 * table.size
    ax = table.plot.barh(width=0.78, figsize=(8, height), color=colors)
    for series in ax.containers:
        labels = [f"{v:.{digits}f}".replace(".", ",") for v in series.datavalues]
        ax.bar_label(series, labels, padding=4, fontsize=9)
    ax.margins(x=0.13)
    ax.invert_yaxis()
    ax.axvline(0, color=GRAY, linewidth=0.7)
    _show(ax, title, xlabel)


def rhythm(data):
    rates = 100 * data[["rate0", "rate1"]]
    rates.columns = ["Без SMS", "С SMS"]
    _bars(rates, [BLUE, TEAL], "Сколько обычных интервалов прошло с последней покупки?",
          "Доля покупателей, %")


def coverage(data):
    lines = data.pivot(index="pct", columns="model", values="uplift")
    lines = lines[["final", "baseline", "response"]].rename(columns=NAMES)
    ax = lines.plot(figsize=(8, 3.4), color=[TEAL, BLUE, ORANGE], linewidth=2)
    ax.axvline(10, color=GRAY, linestyle="--", linewidth=1)
    ax.set_xticks(range(0, 101, 10))
    for line, offset in zip(lines, [(6, 6), (-37, -9), (6, 11)]):
        ax.annotate(f"{lines.loc[10, line]:.2f}".replace(".", ","), (10, lines.loc[10, line]),
                    xytext=offset, textcoords="offset points", fontsize=9)
    _show(ax, "Прирост на 1 000 SMS при разном бюджете", "Доля клиентов в рассылке, %")


def intervals(data, title):
    """Точка — разница двух оценок. Линия — парный 95%-й интервал."""
    fig, ax = plt.subplots(figsize=(7.5, 0.8 * len(data)))
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
    ax.hlines(data.index, data.low, data.high, color=BLUE, linewidth=2.7)
    colors = np.where((data.low <= 0) & (data.high >= 0), ORANGE, TEAL)
    ax.scatter(data.delta, data.index, color=colors, s=65, zorder=3)
    for label, row in data.iterrows():
        ax.annotate(f"{row.delta:+.2f}".replace(".", ","), (row.delta, label),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.margins(y=.24)
    ax.invert_yaxis()
    _show(ax, title, "Разница на 1 000 SMS и 95%-й интервал", legend=False)


def importance(data):
    values = data.pivot(index="group", columns="model", values="mean_abs_shap")
    values = values[["final", "baseline"]].sort_values("final", ascending=False)
    _bars(values.rename(index=BLOCKS, columns=NAMES), [TEAL, BLUE],
          "Что сильнее всего влияет на прогноз?", "Средний модуль вклада SHAP на 1 000 SMS")


def example(data):
    client = data[data.case == "final_only"]
    values = client.pivot(index="group", columns="model", values="shap")
    values["lime"] = client[client.model == "final"].set_index("group").lime
    values = values[["final", "lime", "baseline"]].sort_values("final", ascending=False)
    values.columns = ["SHAP для T", "LIME для T", "SHAP для CatBoost"]
    _bars(values.rename(index=BLOCKS), [TEAL, ORANGE, BLUE],
          "Почему клиент попал только в список T?", "Вклад в прогноз на 1 000 SMS")


def deciles(data):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = data.group.astype(int)
    ax.plot(x, data.predicted, "o-", color=TEAL, label="Прогноз T")
    ax.errorbar(x, data.uplift, yerr=1.96 * data.se, fmt="o", color=ORANGE,
                capsize=3, label="Оценка по группам и 95%-й интервал")
    ax.axhline(0, color=GRAY, linewidth=0.7)
    ax.set_xticks(x)
    _show(ax, "Прирост на 1 000 SMS в десяти частях списка", "Дециль от большего прогноза к меньшему")


def ages(shares):
    _bars(100 * shares, [GRAY, TEAL, ORANGE, BLUE], "Возрастной состав аудитории и трёх списков",
          "Доля соответствующей возрастной группы, %", digits=2)

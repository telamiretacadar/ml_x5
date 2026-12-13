"""Деление клиентов, оценка рассылки и сравнение двух списков."""

import numpy as np
import pandas as pd


def _quotas(counts, size):
    """Раздаём целые места пропорционально размерам групп."""
    exact = counts * (size / counts.sum())
    places = np.floor(exact).astype(int)
    # После округления оставшиеся места получают наибольшие дробные остатки.
    order = np.argsort(-(exact - places), kind="stable")
    places[order[:size - places.sum()]] += 1
    return places


def split_clients(data):
    """Повторяем разбиение предыдущих этапов по четырём сочетаниям SMS и покупки."""
    rng = np.random.default_rng(42)
    groups = data.groupby(["treatment_flg", "target"]).indices
    rows = [rng.permutation(group) for group in groups.values()]
    counts = np.array([len(group) for group in rows])
    fifth = len(data) // 5
    train_n = _quotas(counts, len(data) - 2 * fifth)
    val_n = _quotas(counts - train_n, fifth)

    parts = [[], [], []]
    for group, a, b in zip(rows, train_n, val_n):
        parts[0].extend(group[:a])
        parts[1].extend(group[a:a + b])
        parts[2].extend(group[a + b:])
    return [data.iloc[rng.permutation(part)].reset_index(drop=True) for part in parts]


def ranking(data, score):
    """Сначала большой прогноз. При равенстве берём воспроизводимый порядок по ID."""
    if np.shape(score) != (len(data),) or not np.isfinite(score).all():
        raise ValueError("Нужен один числовой прогноз для каждого клиента.")
    ids = data.client_id.astype(str)
    tie = pd.util.hash_pandas_object(ids, index=False)
    return np.lexsort((ids, tie, -np.asarray(score)))


def arm_stats(data):
    """Сколько клиентов и покупателей в двух группах, какова разница на тысячу."""
    sms = data.treatment_flg == 1
    n1, n0 = sms.sum(), (~sms).sum()
    y1, y0 = data.loc[sms, "target"].sum(), data.loc[~sms, "target"].sum()
    if not n1 or not n0:
        raise ValueError("Для сравнения нужны обе группы эксперимента.")
    p1, p0 = y1 / n1, y0 / n0
    effect = 1000 * (p1 - p0)
    # Обычный интервал для заданной группы. Для списков ниже применяем бутстрэп.
    se = 1000 * np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return dict(n=len(data), n1=n1, y1=y1, n0=n0, y0=y0, rate1=p1, rate0=p0,
                uplift=effect, se=se, low=effect - 1.96 * se, high=effect + 1.96 * se)


def uplift_at(data, score, fraction=0.1):
    top = ranking(data, score)[:int(len(data) * fraction)]
    return arm_stats(data.iloc[top])["uplift"]


def evaluate(data, scores):
    """Случайный отбор в среднем даёт эффект по всей аудитории."""
    rows = {}
    for name, score in scores.items():
        order = ranking(data, score)
        rows[name] = arm_stats(data.iloc[order[:len(data) // 10]])
        rows[name]["at20"] = arm_stats(data.iloc[order[:len(data) // 5]])["uplift"]
    rows["random"] = arm_stats(data)
    rows["random"]["at20"] = rows["random"]["uplift"]
    return pd.DataFrame.from_dict(rows, orient="index").drop(columns=["low", "high", "se"])


def bootstrap(data, scores, repeats=2000, seed=42):
    """В каждом повторе все модели оцениваем на одних и тех же клиентах."""
    n = len(data)
    rng = np.random.default_rng(seed)
    chances = np.full(n, 1 / n)
    sms = data.treatment_flg.to_numpy(bool)
    y = data.target.to_numpy()
    orders = {name: ranking(data, s) for name, s in scores.items()}
    samples = {name: [] for name in [*scores, "random"]}

    for _ in range(repeats):
        # Сколько раз каждый клиент попал в выборку из n человек с возвращением.
        copies = rng.multinomial(n, chances)
        p1 = np.average(y[sms], weights=copies[sms])
        p0 = np.average(y[~sms], weights=copies[~sms])
        samples["random"].append(1000 * (p1 - p0))

        for name, order in orders.items():
            # Даже у зафиксированной модели граница списка меняется.
            top = np.repeat(order, copies[order])[:n // 10]
            sent = sms[top]
            diff = y[top[sent]].mean() - y[top[~sent]].mean()
            samples[name].append(1000 * diff)
    return pd.DataFrame(samples)


def intervals(estimates, samples):
    """Границы для каждого правила отбора по отдельности."""
    result = estimates[["uplift"]].copy()
    result["low"] = samples.quantile(.025)
    result["high"] = samples.quantile(.975)
    return result


def differences(data, scores, estimates, samples, pairs):
    """Вычитаем оценки внутри каждого повтора, затем берём границы интервала."""
    top = {key: set(ranking(data, s)[:len(data) // 10]) for key, s in scores.items()}
    rows = []
    for a, b in pairs:
        delta = estimates.loc[a, "uplift"] - estimates.loc[b, "uplift"]
        low, high = (samples[a] - samples[b]).quantile([0.025, 0.975])
        overlap = len(top[a] & top[b]) if b != "random" else np.nan
        rows.append([a, b, delta, low, high, overlap])
    return pd.DataFrame(rows, columns=["left", "right", "delta", "low", "high", "overlap"])


# Читаем пару как «первый результат минус второй».
VALIDATION_PAIRS = [
    ("iqr", "baseline"), ("forest", "baseline"),
    ("cv_full", "cv_no_rhythm"), ("cv_full", "cv_no_rhythm_fixed"), ("cv_full", "cv_no_age"),
    ("final", "cv_full"), ("final", "original"), ("final", "cv_shared"),
    ("final", "no_rhythm"), ("final", "no_card"), ("final", "no_age"),
    ("final", "transactions"), ("final", "no_indicators"), ("final", "cat_full"),
    ("t", "s"), ("t", "x"), ("t", "dr"), ("shap", "final"), ("combined", "final"),
    ("final", "response"), ("final", "baseline"), ("final", "random"),
]


def adjusted(data, scores, probabilities):
    """Дополнительная оценка AIPW при вероятности назначения SMS 1/2."""
    p0, p1 = probabilities.T
    t, y = data.treatment_flg.to_numpy(), data.target.to_numpy()
    corrected = 1000 * (p1 - p0 + 2 * t * (y - p1) - 2 * (1 - t) * (y - p0))
    result = {}
    for name, score in scores.items():
        top = ranking(data, score)[:len(data) // 10]
        result[name] = corrected[top].mean()
    result["random"] = corrected.mean()
    return pd.Series(result, name="aipw")

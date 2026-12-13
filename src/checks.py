"""Дополнительные проверки. Ни одна из них не использует тест для выбора модели."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .data import FEATURES
from .metrics import arm_stats, bootstrap, ranking, uplift_at
from .models import fit_t


def balance(train):
    """Разница средних в единицах общего стандартного отклонения (SMD)."""
    x = train[FEATURES]
    sms = train.treatment_flg == 1
    a, b = x[sms], x[~sms]
    scale = np.sqrt((a.var() + b.var()) / 2)
    return pd.DataFrame({
        "missing": x.isna().sum(), "q01": x.quantile(.01), "median": x.median(),
        "q99": x.quantile(.99), "sms": a.mean(), "control": b.mean(),
        "smd": (a.mean() - b.mean()) / scale, "missing_delta": a.isna().mean() - b.isna().mean(),
    })


def drift(train, val, columns):
    """KS — наибольший разрыв между долями значений до одного и того же порога."""
    rows = []
    for col in columns:
        a, b = train[col], val[col]
        x, y = np.sort(a.dropna()), np.sort(b.dropna())
        grid = np.union1d(x, y)
        fx = np.searchsorted(x, grid, side="right") / len(x)
        fy = np.searchsorted(y, grid, side="right") / len(y)
        rows.append(dict(feature=col, mean_train=a.mean(), mean_val=b.mean(),
                         median_train=a.median(), median_val=b.median(),
                         missing_train=a.isna().mean(), missing_val=b.isna().mean(),
                         smd=(b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2),
                         ks=np.max(np.abs(fx - fy))))
    return pd.DataFrame(rows).set_index("feature")


def history(train, val, scores):
    """В каждой группе покупательской истории выделяем собственные 10%."""
    threshold = train.frequency.median()
    short = val.frequency < threshold
    rows, draws = [], []
    for label, mask, seed in [("short", short, 42), ("long", ~short, 43)]:
        group = val[mask]
        preds = {key: scores[key][mask] for key in ["final", "no_rhythm"]}
        k = len(group) // 10
        a, b = [ranking(group, score)[:k] for score in preds.values()]
        with_rhythm = arm_stats(group.iloc[a])["uplift"]
        without = arm_stats(group.iloc[b])["uplift"]
        sample = bootstrap(group, preds, seed=seed)
        gain = sample.final - sample.no_rhythm
        draws.append(gain)
        rows.append(dict(group=label, threshold=threshold, n=len(group), k=k,
                         final=with_rhythm, no_rhythm=without, overlap=len(set(a) & set(b)),
                         delta=with_rhythm - without, low=gain.quantile(.025), high=gain.quantile(.975)))
    # Сравниваем прибавки в двух непересекающихся группах.
    contrast = draws[1] - draws[0]
    difference = rows[1]["delta"] - rows[0]["delta"]
    return pd.DataFrame(rows).set_index("group"), (difference, *contrast.quantile([.025, .975]))


def _quality(y, p):
    return dict(rate=y.mean(), mean_probability=p.mean(), brier=brier_score_loss(y, p),
                logloss=log_loss(y, p), auc=roc_auc_score(y, p))


def age_groups(data):
    groups = pd.cut(data.age_clean, [17, 34, 54, 100], labels=["18–34", "35–54", "55–100"])
    return groups.cat.add_categories(["Неизвестен"]).fillna("Неизвестен")


def _segments(data, rank):
    # Размер первой группы совпадает с бюджетом даже при остатке от деления.
    limits = len(data) * np.arange(1, 10) // 10
    return {
        "decile": np.searchsorted(limits, rank) + 1,
        "age": age_groups(data),
        "frequency": pd.cut(data.frequency, [-1, 2, 6, 13, 27, np.inf],
                            labels=["До 2", "3–6", "7–13", "14–27", "28 и более"]),
        "recency": pd.cut(data.recency, [-1, 2, 6, 13, np.inf],
                          labels=["0–2", "3–6", "7–13", "14 и более"]),
        "tenure": pd.cut(data.card_tenure_days, [-1, 30, 180, 365, np.inf],
                         labels=["До 30", "31–180", "181–365", "366 и более"]),
    }


def errors(val, models):
    """Качество вероятностей, расхождения в группах и примеры крупных ошибок."""
    t, y = val.treatment_flg.to_numpy(), val.target.to_numpy()
    metrics, groups, cases = [], [], []
    for name, model in models.items():
        p0, p1 = model.predict_arms(val).T
        p = np.where(t == 1, p1, p0)  # Можно проверить только наблюдавшийся вариант.
        score = 1000 * (p1 - p0)
        rank = ranking(val, score).argsort() + 1
        selected = rank <= len(val) // 10
        for arm, mask in [("all", t >= 0), ("sms", t == 1), ("control", t == 0)]:
            metrics.append(dict(model=name, arm=arm, n=mask.sum(), **_quality(y[mask], p[mask])))

        for axis, labels in _segments(val, rank).items():
            for label, idx in val.groupby(labels, observed=True).indices.items():
                facts = arm_stats(val.iloc[idx])
                prediction = score[idx].mean()
                groups.append(dict(model=name, axis=axis, group=str(label), **facts,
                                   predicted=prediction, residual=facts["uplift"] - prediction,
                                   selected=selected[idx].sum(), selection_rate=selected[idx].mean(),
                                   **_quality(y[idx], p[idx])))

        for (arm, outcome), idx in val.groupby(["treatment_flg", "target"]).indices.items():
            i = idx[np.argmax(np.abs(y[idx] - p[idx]))]
            cases.append(dict(model=name, t=arm, y=outcome, probability=p[i], score=score[i],
                              rank=rank[i], **val.iloc[i][FEATURES].to_dict()))
    return pd.DataFrame(metrics), pd.DataFrame(groups), pd.DataFrame(cases)


def age_stress(val, model, original):
    """Постепенно скрываем известный возраст. Модель остаётся прежней."""
    rng = np.random.default_rng(2026)
    order = rng.permutation(np.flatnonzero(val.age_clean.notna()))
    k = len(val) // 10
    top = set(ranking(val, original)[:k])
    rows = []
    for loss in [0, .25, .5, 1]:
        x = val[FEATURES].copy()
        x.loc[x.index[order[:int(loss * len(order))]], "age_clean"] = np.nan
        score = model.score(x)
        overlap = len(top.intersection(ranking(val, score)[:k]))
        rows.append(dict(loss=loss, missing=x.age_clean.isna().mean(), overlap=overlap,
                         score=1000 * score.mean(), uplift=uplift_at(val, score)))
    return pd.DataFrame(rows)


def stability(train, val, original, repeats=30):
    """Обучаем T заново на разных случайных 80% обучающей части."""
    rng = np.random.default_rng(501)
    k = len(val) // 10
    top = set(ranking(val, original)[:k])
    rows = []
    for i in range(repeats):
        idx = rng.choice(len(train), int(.8 * len(train)), replace=False)
        score = fit_t(train.iloc[idx]).score(val)
        overlap = len(top.intersection(ranking(val, score)[:k]))
        rows.append(dict(repeat=i+1, fit=len(idx), overlap=overlap, uplift=uplift_at(val, score),
                         correlation=np.corrcoef(original, score)[0, 1]))
    return pd.DataFrame(rows)


def coverage(val, scores):
    """Расширяем один и тот же список и заново считаем эффект."""
    rows = []
    for name, score in scores.items():
        order = ranking(val, score)
        for pct in [1, 2, *range(5, 101, 5)]:
            top = order[:len(val) * pct // 100]
            stats = arm_stats(val.iloc[top])
            predicted = 1000 * score[top].mean() if name != "response" else np.nan
            rows.append(dict(model=name, pct=pct, **stats, predicted=predicted,
                             gain_per_1000_clients=stats["uplift"] * len(top) / len(val)))
    return pd.DataFrame(rows)

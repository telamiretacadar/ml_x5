"""SHAP и LIME объясняют прогноз 1000 × (p1 − p0). Истинный эффект SMS
для конкретного клиента по этим вкладам определить нельзя.
"""

from collections import defaultdict
from itertools import product
from math import comb

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error

from .data import AGE, CARD, FEATURES, RHYTHM
from .metrics import ranking


# Обычно меняем всю историю визитов вместе, чтобы сохранить связь полей.
GROUPS = {
    "visits": ["recency", "frequency", *RHYTHM],
    "monetary": ["monetary"],
    "card": CARD,
    "age": AGE,
}
DETAIL = {
    "recency": ["recency"],
    "frequency_rhythm": ["frequency", *RHYTHM],
    "monetary": ["monetary"],
    "card": CARD,
    "age": AGE,
}
RAW = {name: [name] for name in FEATURES}
N_BACKGROUND, N_SAMPLE = 128, 2048
LIME_FIT, LIME_CHECK = 256, 128
SEEDS, WIDTHS = (42, 43, 44), (0.75, 1.25)


def _masks(groups):
    """Все комбинации групп. True оставляет группу клиента, False заменяет её."""
    return np.array(list(product([False, True], repeat=len(groups))))


def _hybrids(points, donors, groups):
    """Все замены в одной строке берём у одного клиента из train (донора)."""
    masks = _masks(groups)
    keep = {}
    for i, fields in enumerate(groups.values()):
        for field in fields:
            keep[field] = masks[:, i]

    # Оси массива идут в порядке «клиент, маска, донор, признак».
    by_feature = np.column_stack([keep[field] for field in FEATURES])
    rows = np.where(by_feature[:, None, :], points[:, None, None, :], donors)
    data = pd.DataFrame(rows.reshape(-1, len(FEATURES)), columns=FEATURES)
    if groups == DETAIL:
        # Давность и интервал могли прийти от разных людей.
        data["relative_gap"] = data.recency / data.median_gap
    return data


def _coalitions(model, clients, background, groups):
    """Для каждой маски усредняем прогноз по всем донорам фона."""
    points = clients[FEATURES].to_numpy(float)
    donors = background[FEATURES].to_numpy(float)
    n_masks = 2 ** len(groups)
    # За один раз создаём до 131 072 строк, чтобы не занять всю память.
    batch = max(1, 131_072 // (n_masks * len(donors)))
    values = []
    for start in range(0, len(points), batch):
        rows = _hybrids(points[start:start + batch], donors, groups)
        predictions = model.score(rows).reshape(-1, n_masks, len(donors))
        values.append(1000 * predictions.mean(axis=2))
    return np.vstack(values)


def _shap(values, groups):
    """Вклад группы — среднее изменение прогноза при её добавлении."""
    masks = _masks(groups)
    m = len(groups)
    effects = {}
    for i, name in enumerate(groups):
        # При таком порядке масок пары с группой и без неё идут в одном порядке.
        present = masks[:, i]
        changes = values[:, present] - values[:, ~present]
        # Каждый размер набора получает вес 1/m, поровну на все наборы размера k.
        sizes = masks[~present].sum(axis=1)
        weights = [1 / (m * comb(m - 1, k)) for k in sizes]
        effects[name] = changes @ weights
    return pd.DataFrame(effects)


def _table(name, clients, scores, values, groups):
    effects = _shap(values, groups)
    base = values[:, 0]  # Пустая маска даёт средний прогноз по фону.
    np.testing.assert_allclose(base + effects.sum(axis=1), scores, atol=1e-8, rtol=0)
    return pd.DataFrame(dict(client_id=clients.client_id.to_numpy(), model=name,
                             score=scores, base=base, **effects))


def _lime(model, point, train, score):
    """Приближаем прогноз линейной моделью на 16 масках одного клиента."""
    masks = _masks(GROUPS).astype(float)
    changed = (1 - masks).sum(axis=1)
    x_fit = np.repeat(masks, LIME_FIT, axis=0)
    # Для проверки берём других доноров и убираем последнюю маску (сам клиент).
    x_check = np.repeat(masks[:-1], LIME_CHECK, axis=0)
    rows = []
    for seed in SEEDS:
        donors = train.sample(n=LIME_FIT + LIME_CHECK, random_state=seed)
        data = _hybrids(point, donors[FEATURES].to_numpy(float), GROUPS)
        scores = 1000 * model.score(data).reshape(len(masks), -1)
        y_fit = scores[:, :LIME_FIT].ravel()
        y_check = scores[:-1, LIME_FIT:].ravel()
        for width in WIDTHS:
            # Чем меньше групп заменили, тем больше вес примера.
            weights = np.exp(-changed / (2 * width**2))
            fit_weights = np.repeat(weights, LIME_FIT)
            check_weights = np.repeat(weights[:-1], LIME_CHECK)
            local = Ridge(alpha=1).fit(x_fit, y_fit, sample_weight=fit_weights)
            prediction = local.intercept_ + local.coef_.sum()
            predicted = local.predict(x_check)
            rows.append(dict(
                seed=seed, width=width, intercept=local.intercept_, prediction=prediction,
                abs_error=abs(prediction - score),
                r2=r2_score(y_check, predicted, sample_weight=check_weights),
                rmse=root_mean_squared_error(y_check, predicted, sample_weight=check_weights),
                **dict(zip(GROUPS, local.coef_)),
            ))
    return pd.DataFrame(rows)


def _compare_local(row, lime, identity):
    """Сопоставляем вклады SHAP и LIME, затем проверяем устойчивость LIME."""
    # Первая строка — основной расчёт. Во второй меняется только ширина окна.
    main, wide = lime.iloc[0], lime.iloc[1]
    groups = list(GROUPS)
    by_seed = lime.loc[lime.width == WIDTHS[0], groups]
    effects = []
    for group in groups:
        effects.append(dict(**identity, group=group, shap=row[group],
                            lime=main[group], lime_sd=by_seed[group].std()))

    metrics = dict(
        shap_error=abs(row.base + row[groups].sum() - row.score),
        lime_intercept=main.intercept, lime_prediction=main.prediction,
        lime_error=main.abs_error, lime_r2=main.r2, lime_rmse=main.rmse,
        lime_max_delta=(by_seed.max() - by_seed.min()).max(),
        lime_width_delta=(main[groups] - wide[groups]).abs().max(),
    )
    return effects, metrics


def _cases(ranks):
    """Выбираем шесть примеров только по местам в двух очередях."""
    final, baseline = ranks["final"], ranks["baseline"]
    k = len(final) // 10
    in_final, in_baseline = final <= k, baseline <= k

    def middle(rank, mask):
        indices = np.flatnonzero(mask)
        ordered = indices[np.argsort(rank[indices])]
        return ordered[len(ordered) // 2]

    return {
        "both": middle(final, in_final & in_baseline),
        "final_only": middle(final, in_final & ~in_baseline),
        "baseline_only": middle(baseline, in_baseline & ~in_final),
        "boundary": np.flatnonzero(final == k)[0],
        "low": middle(final, final > len(final) - k),
        "first": final.argmin(),
    }


def run_explanations(train, val, final, baseline):
    """Сравниваем модели на одних и тех же клиентах с общим фоном из train."""
    fields = ["client_id", *FEATURES]
    train = train[fields].reset_index(drop=True)
    val = val[fields].reset_index(drop=True)
    models = {"final": final, "baseline": baseline}
    arms, scores, ranks = {}, {}, {}
    for name, model in models.items():
        arms[name] = model.predict_arms(val[FEATURES])
        p0, p1 = arms[name].T
        scores[name] = p1 - p0
        ranks[name] = ranking(val, scores[name]).argsort() + 1

    cases = _cases(ranks)
    chosen = val.iloc[list(cases.values())]
    sample = val.sample(n=N_SAMPLE, random_state=43)
    clients = pd.concat([sample, chosen])
    background = train.sample(n=N_BACKGROUND, random_state=42)

    # Для сравнения train и validation берём отдельную выборку вне фона.
    reference = train.drop(background.index).sample(n=N_SAMPLE, random_state=43)
    values = _coalitions(final, reference, background, GROUPS)
    tables = defaultdict(list)
    reference_score = 1000 * final.score(reference[FEATURES])
    tables["shap_train"].append(_table("final", reference, reference_score, values, GROUPS))
    local, effects = [], []
    for name, model in models.items():
        y = 1000 * scores[name][clients.index]
        values = _coalitions(model, clients, background, DETAIL)
        detail = _table(name, clients, y, values, DETAIL)
        # Из 32 масок оставляем 16, где давность и ритм всегда меняются вместе.
        masks = _masks(DETAIL)
        together = masks[:, 0] == masks[:, 1]
        grouped = _table(name, clients, y, values[:, together], GROUPS)
        tables["shap_sample"].append(grouped.iloc[:N_SAMPLE])
        tables["shap_detail"].append(detail.iloc[:N_SAMPLE])
        tables["local_detail"].append(detail.iloc[N_SAMPLE:].assign(case=list(cases)))

        # Отдельные поля могут дать нереалистичные сочетания. Это проверка группировки.
        raw_values = _coalitions(model, chosen, background, RAW)
        raw = _table(name, chosen, y[N_SAMPLE:], raw_values, RAW)
        tables["local_raw"].append(raw.assign(case=list(cases)))

        examples = grouped.iloc[N_SAMPLE:].assign(case=list(cases)).set_index("case")
        for case, idx in cases.items():
            row = examples.loc[case]
            identity = dict(case=case, client_id=row.client_id, model=name)
            point = val[FEATURES].iloc[[idx]].to_numpy(float)
            lime = _lime(model, point, train, row.score)
            tables["lime_checks"].append(lime.assign(**identity))

            contributions, metrics = _compare_local(row, lime, identity)
            effects.extend(contributions)
            rank = ranks[name][idx]
            p0, p1 = arms[name][idx]
            local.append(dict(**identity, rank=rank, selected=rank <= len(val) // 10,
                              p0=p0, p1=p1, score=row.score, base=row.base, **metrics))

    results = {key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()}
    results["explain_cases"] = pd.DataFrame(local)
    results["local_effects"] = pd.DataFrame(effects)
    # Средний модуль показывает силу влияния, среднее со знаком — направление.
    sample = results["shap_sample"].melt(id_vars="model", value_vars=list(GROUPS),
                                         var_name="group", value_name="shap")
    by_group = sample.groupby(["model", "group"], sort=False).shap
    results["shap_global"] = by_group.agg(
        n="size", mean_abs_shap=lambda x: x.abs().mean(), mean_shap="mean"
    ).reset_index()
    return results


def lime_agreement(effects, checks):
    """Совпал ли самый сильный по модулю блок у SHAP и LIME?"""
    keys = ["model", "case"]
    shap = effects.pivot(index=keys, columns="group", values="shap")
    main_block = shap.abs().idxmax(axis=1)
    lime = checks.set_index(keys)
    lime_block = lime[list(GROUPS)].abs().idxmax(axis=1)
    matches = lime_block == main_block.reindex(lime.index)
    default = (lime.seed == 42) & (lime.width == 0.75)
    return matches[default], matches


def age_contribution(shap, val):
    """Вклад возраста в решение T для трёх возрастных групп."""
    sample = shap[["client_id", "age"]].merge(val[["client_id", "age_clean"]], on="client_id")
    ages = pd.cut(sample.age_clean, [17, 34, 54, 100], labels=["18–34", "35–54", "55–100"])
    return sample.groupby(ages).age.agg(n="size", mean="mean",
                                       q10=lambda x: x.quantile(.1), q90=lambda x: x.quantile(.9))

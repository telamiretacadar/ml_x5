"""Как оценить эффект SMS и сравнить способы его прогнозирования."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import AGE, CARD, FEATURES, RFM, RHYTHM
from .metrics import uplift_at


# 1. Основная модель. Две регрессии используют одни и те же признаки.

FLAG = "redeemed_by_cutoff"


class Preparation:
    """Медианы, набор индикаторов и шкалы определяем только по обучающим клиентам."""

    def __init__(self, train, features, indicators=True, binary_01=True):
        self.features = list(features)
        self.binary_01 = binary_01
        self.imputer = SimpleImputer(strategy="median", add_indicator=indicators)
        self.imputer.set_output(transform="pandas")
        x = self.imputer.fit_transform(self._log(train))

        # При одном дне покупок неизвестны медиана пауз и отношение к ней.
        # Дублирование индикатора ослабило бы L2-штраф на этот признак.
        gap = "missingindicator_median_gap"
        relative = "missingindicator_relative_gap"
        if gap in x and relative in x and x[gap].equals(x[relative]):
            x = x.drop(columns=relative)
        if binary_01:
            x = x.drop(columns="missingindicator_" + FLAG, errors="ignore")

        self.columns = list(x)
        self.scale = self.columns
        if binary_01:
            self.scale = [col for col in self.columns if col in features and col != FLAG]
        self.scaler = StandardScaler().fit(x[self.scale])

    def _log(self, data):
        x = np.log1p(data[self.features])
        if self.binary_01 and FLAG in self.features:
            x[FLAG] = data[FLAG]
        return x

    def transform(self, data):
        x = self.imputer.transform(self._log(data))[self.columns]
        x[self.scale] = self.scaler.transform(x[self.scale])
        return x.to_numpy()


def _logistic(c=0.01):
    return LogisticRegression(C=c, solver="lbfgs", max_iter=500, tol=1e-6)


@dataclass
class LogisticT:
    prep: Preparation
    control: LogisticRegression
    sms: LogisticRegression

    def predict_arms(self, data):
        x = self.prep.transform(data)
        p0 = self.control.predict_proba(x)[:, 1]
        p1 = self.sms.predict_proba(x)[:, 1]
        return np.column_stack((p0, p1))

    def score(self, data):
        p0, p1 = self.predict_arms(data).T
        return p1 - p0


def fit_t(train, features=FEATURES, c=0.01, indicators=True, binary_01=True):
    """Учим прогноз покупки отдельно в контроле и среди получателей SMS."""
    prep = Preparation(train, features, indicators, binary_01)
    x = prep.transform(train)
    sms = train.treatment_flg.to_numpy() == 1
    y = train.target.to_numpy()
    control_model = _logistic(c).fit(x[~sms], y[~sms])
    sms_model = _logistic(c).fit(x[sms], y[sms])
    return LogisticT(prep, control_model, sms_model)


# 2. Базовая модель. Один CatBoost видит и признаки, и назначение SMS.

def _catboost(iterations=220, depth=5):
    return CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=0.055, l2_leaf_reg=3,
        loss_function="Logloss", random_seed=42, thread_count=4,
        verbose=False, allow_writing_files=False,
    )


@dataclass
class CatBoostS:
    model: CatBoostClassifier
    features: list

    def predict_arms(self, data):
        x = data[self.features]
        p0 = self.model.predict_proba(x.assign(treatment_flg=0), thread_count=4)[:, 1]
        p1 = self.model.predict_proba(x.assign(treatment_flg=1), thread_count=4)[:, 1]
        return np.column_stack((p0, p1))

    def score(self, data):
        p0, p1 = self.predict_arms(data).T
        return p1 - p0


def fit_catboost(train, features=RFM):
    model = _catboost()
    model.fit(train[[*features, "treatment_flg"]], train.target)
    return CatBoostS(model, list(features))


# 3. Подбор C. Чем меньше C, тем сильнее штраф за большие коэффициенты.

C_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
CV_FEATURES = {
    "cv_no_age": RFM + RHYTHM + CARD,
    "cv_no_rhythm": RFM + CARD + AGE,
    "cv_full": FEATURES,
    "cv_shared": FEATURES,
}


def _groups(train, x, check_x):
    """Для каждой регрессии нужны свои строки обучения и все строки проверки."""
    groups = []
    for arm in (0, 1):
        rows = train.treatment_flg.to_numpy() == arm
        groups.append((x[rows], train.target.to_numpy()[rows], check_x))
    return groups


def _cv_groups(train, check, name):
    """Внутри фолда готовим данные один раз для всех значений C."""
    features = CV_FEATURES[name]
    if name == "cv_shared":
        prep = Preparation(train, features)
        return _groups(train, prep.transform(train), prep.transform(check))

    # В ранней версии у каждой группы свои медианы и шкалы.
    # Стандартизируем в том числе флаги и сохраняем все индикаторы.
    groups = []
    for arm in (0, 1):
        part = train.loc[train.treatment_flg == arm]
        prep = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        x = prep.fit_transform(np.log1p(part[features]))
        check_x = prep.transform(np.log1p(check[features]))
        groups.append((x, part.target.to_numpy(), check_x))
    return groups


def _t_score(groups, c=0.01):
    probabilities = []
    for x, y, check_x in groups:
        model = _logistic(c).fit(x, y)
        probabilities.append(model.predict_proba(check_x)[:, 1])
    p0, p1 = probabilities
    return p1 - p0


def tune(train, val):
    """Выбираем первый максимум среднего Uplift@10 на трёх частях train."""
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    strata = 2 * train.treatment_flg + train.target
    records = []
    for name in CV_FEATURES:
        results = {c: [] for c in C_GRID}
        for learn, holdout in folds.split(train, strata):
            check = train.iloc[holdout]
            groups = _cv_groups(train.iloc[learn], check, name)
            for c in C_GRID:
                results[c].append(uplift_at(check, _t_score(groups, c)))
        for c, values in results.items():
            records.append([name, c, *values, np.mean(values)])

    cv = pd.DataFrame(records, columns=["model", "C", "fold1", "fold2", "fold3", "mean"])
    winners = cv.groupby("model")["mean"].idxmax()
    cv["selected"] = cv.index.isin(winners)
    best = cv.loc[winners].set_index("model")["C"]

    # Только теперь применяем выбранные настройки к validation.
    scores = {}
    for name in CV_FEATURES:
        groups = _cv_groups(train, val, name)
        scores[name] = _t_score(groups, best[name])
        if name == "cv_full":
            scores["original"] = _t_score(groups, 0.01)
        if name == "cv_no_rhythm":
            scores["cv_no_rhythm_fixed"] = _t_score(groups, best["cv_full"])
    return cv, scores


# 4. Сравнение алгоритмов на одинаковых признаках.

def _interactions(x, treatment):
    """Добавляем назначение SMS и его произведения с признаками."""
    t = (np.broadcast_to(treatment, len(x)) - 0.5)[:, None]
    return np.column_stack((x, t, x * t))


def algorithms(train, val):
    """В этом сравнении стандартизируем и двоичные признаки. P(SMS) = 0,5."""
    t = train.treatment_flg.to_numpy()
    y = train.target.to_numpy()
    model = fit_t(train, binary_01=False)
    x = model.prep.transform(train)
    z = model.prep.transform(val)

    # S. Одна регрессия учитывает взаимодействия признаков с назначением.
    s = _logistic().fit(_interactions(x, t), y)
    p0 = s.predict_proba(_interactions(z, 0))[:, 1]
    p1 = s.predict_proba(_interactions(z, 1))[:, 1]

    # X. Недостающий исход оценивает регрессия противоположной группы.
    control, sms = t == 0, t == 1
    d0 = model.sms.predict_proba(x[control])[:, 1] - y[control]
    d1 = y[sms] - model.control.predict_proba(x[sms])[:, 1]
    tau0 = Ridge(alpha=100).fit(x[control], d0).predict(z)
    tau1 = Ridge(alpha=100).fit(x[sms], d1).predict(z)

    # DR. Для каждого клиента прогнозируем обе вероятности без его строки
    # в обучении. Затем корректируем разницу по фактической ошибке прогноза.
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=2718)
    mu = np.empty((len(train), 2))
    for learn, holdout in folds.split(train, 2 * t + y):
        inner = fit_t(train.iloc[learn], binary_01=False)
        mu[holdout] = inner.predict_arms(train.iloc[holdout])
    mu0, mu1 = mu.T
    effect = mu1 - mu0 + 2 * t * (y - mu1) - 2 * (1 - t) * (y - mu0)
    dr = Ridge(alpha=100).fit(x, effect).predict(z)
    return {"t": model.score(val), "s": p1 - p0, "x": (tau0 + tau1) / 2, "dr": dr}


# 5. Дополнительный эксперимент. Используем вклады TreeSHAP как признаки.

def _shap_vectors(model, data):
    pool = Pool(data[FEATURES])
    values = model.get_feature_importance(pool, type="ShapValues", thread_count=4)
    raw = model.predict(pool, prediction_type="RawFormulaVal", thread_count=4)
    error = np.max(np.abs(values.sum(axis=1) - raw))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError("Сумма вкладов и свободного члена не совпадает с логитом CatBoost.")
    return values[:, :-1], error  # Свободный член в признаки не включаем.


def _oof_shap(train, val):
    """Каждый клиент train получает вклады модели, которая не видела его покупку.
    Для validation усредняем вклады трёх моделей. Назначение SMS им не передаём.
    """
    folds = KFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.empty((len(train), len(FEATURES)))
    external = np.zeros((len(val), len(FEATURES)))
    audit = []
    for i, (learn, holdout) in enumerate(folds.split(train), 1):
        fit, check = train.iloc[learn], train.iloc[holdout]
        model = _catboost(iterations=60, depth=4)
        model.fit(fit[FEATURES], fit.target)
        oof[holdout], error = _shap_vectors(model, check)
        vectors, val_error = _shap_vectors(model, val)
        external += vectors / folds.n_splits

        losses = []
        for part in (fit, check):
            probabilities = model.predict_proba(part[FEATURES], thread_count=4)
            losses.append(log_loss(part.target, probabilities, labels=[0, 1]))
        audit.append([i, len(fit), len(check), len(val), *losses, max(error, val_error)])

    columns = ["fold", "n_fit", "n_oof", "n_validation", "logloss_fit", "logloss_oof", "max_abs_error"]
    return oof, external, pd.DataFrame(audit, columns=columns)


def shap_experiment(train, val, final):
    """Сравниваем два набора признаков для той же пары логистических регрессий."""
    oof, external, audit = _oof_shap(train, val)
    scaler = StandardScaler().fit(oof)
    x = scaler.transform(oof)
    z = scaler.transform(external)
    combined_train = np.column_stack((final.prep.transform(train), x))
    combined_val = np.column_stack((final.prep.transform(val), z))
    scores = {
        "shap": _t_score(_groups(train, x, z)),
        "combined": _t_score(_groups(train, combined_train, combined_val)),
    }
    return audit, scores

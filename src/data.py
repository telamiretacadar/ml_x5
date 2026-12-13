"""Как из товаров в чеках получить одну строку на клиента."""

from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CUTOFF = pd.Timestamp("2019-03-18 23:40:03")
DAY = CUTOFF.normalize()
ARCHIVE_NAME = "retailhero-uplift.zip"
ARCHIVE_URL = "https://storage.yandexcloud.net/datasouls-ods/materials/9c6913e5/" + ARCHIVE_NAME
ARCHIVE_SHA256 = "866ace4ff511aa3ad548efba204b61c48048f020ba327616fafc2939c1e00362"

RFM = ["recency", "frequency", "monetary"]
RHYTHM = ["median_gap", "gap_iqr", "relative_gap"]
CARD = ["card_tenure_days", "first_redeem_recency_days", "redeemed_by_cutoff"]
AGE = ["age_clean"]
FEATURES = RFM + RHYTHM + CARD + AGE


def _checked_archive(path):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл {path}. Проверьте путь к архиву.")
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"Архив {path} отличается от исходного. Скачайте его заново по ссылке в README.")
    return path


def _archive_path(archive):
    """Используем готовый архив, а если его нет, скачиваем один раз с ODS."""
    if archive is not None:
        return _checked_archive(Path(archive).expanduser())

    project = Path(__file__).resolve().parents[1]
    cache = Path.home() / ".cache" / "retailhero"
    for folder in (project, cache, Path.home() / "Downloads"):
        path = folder / ARCHIVE_NAME
        if path.is_file():
            return _checked_archive(path)

    print("Скачиваем данные X5 RetailHero (596 МиБ)...", flush=True)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # Сохраняем архив для следующих запусков только после проверки.
        with TemporaryDirectory(dir=cache) as temp:
            partial = Path(temp) / ARCHIVE_NAME
            with urlopen(ARCHIVE_URL, timeout=120) as source, partial.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
                    if target.tell() % (100 * 1024 * 1024) == 0:
                        print(f"Загружено {target.tell() // (1024 * 1024)} МиБ", flush=True)
            return _checked_archive(partial).replace(cache / ARCHIVE_NAME)
    except OSError as error:
        raise RuntimeError(
            f"Не удалось скачать или сохранить данные. Скачайте {ARCHIVE_NAME} по ссылке в README, "
            "положите рядом с ноутбуком и запустите ячейку ещё раз."
        ) from error


def _client_table(zip_file, name, columns):
    with zip_file.open(f"data/{name}.csv") as source:
        table = pd.read_csv(source, usecols=["client_id", *columns], dtype={"client_id": str})
    if table["client_id"].isna().any() or not table["client_id"].is_unique:
        raise ValueError(f"В {name}.csv есть пропуски или повторы client_id.")
    return table.set_index("client_id")


def _read_receipts(zip_file, train_ids, chunk_size=500_000):
    """Один номер чека встречается у разных людей, поэтому ключ состоит из двух полей."""
    key = ["client_id", "transaction_id"]
    points = ["regular_points_spent", "express_points_spent"]
    columns = key + ["transaction_datetime", "purchase_sum", *points, "trn_sum_from_red"]
    # Сумма чека повторяется в строках товаров. Сравниваем минимум и максимум,
    # чтобы проверить согласованность, а складываем только количество строк.
    rules = {
        "first_time": "min", "last_time": "max", "amount": "min", "max_amount": "max",
        "spent": "any", "red": "any", "items": "sum",
    }
    audit = dict(all_item_rows=0, labeled_item_rows=0, invalid_time_rows=0,
                 after_cutoff_rows=0, missing_key_rows=0, invalid_amount_rows=0)
    parts = []
    starts, ends = [], []
    with zip_file.open("data/purchases.csv") as source:
        chunks = pd.read_csv(source, usecols=columns, dtype=dict.fromkeys(key, str), chunksize=chunk_size)
        for rows in chunks:
            time = pd.to_datetime(rows["transaction_datetime"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
            labeled = rows["client_id"].isin(train_ids)
            missing_key = rows[key].isna().any(axis=1)
            valid_sum = np.isfinite(rows["purchase_sum"])
            starts.append(time.min())
            ends.append(time.max())
            audit["all_item_rows"] += len(rows)
            audit["labeled_item_rows"] += int(labeled.sum())
            audit["invalid_time_rows"] += int(time.isna().sum())
            audit["after_cutoff_rows"] += int((time > CUTOFF).sum())
            audit["missing_key_rows"] += int(missing_key.sum())
            audit["invalid_amount_rows"] += int((~valid_sum).sum())

            # Убираем будущие события до поиска списаний.
            rows = rows.loc[labeled & ~missing_key & (time <= CUTOFF)]
            items = rows[key].copy()
            items["first_time"] = items["last_time"] = time.loc[rows.index]
            items["amount"] = items["max_amount"] = rows["purchase_sum"].where(valid_sum)
            items["spent"] = ((rows[points] < 0) & np.isfinite(rows[points])).any(axis=1)
            items["red"] = rows["trn_sum_from_red"] > 0
            items["items"] = 1
            parts.append(items.groupby(key, sort=False, as_index=False).agg(rules))

    # Если граница блока прошла внутри чека, соединяем его части по тем же правилам.
    checks = pd.concat(parts, ignore_index=True)
    del parts
    split = checks.duplicated(key, keep=False)
    joined = checks.loc[split].groupby(key, sort=False, as_index=False).agg(rules)
    checks = pd.concat([checks.loc[~split], joined], ignore_index=True)
    if not checks["transaction_id"].str.fullmatch("[0-9a-f]{10}").all():
        raise ValueError("Изменился формат transaction_id.")
    same_time = checks["first_time"] == checks["last_time"]
    same_sum = checks["amount"] == checks["max_amount"]
    audit.update(
        datetime_min=str(pd.Series(starts).min()), datetime_max=str(pd.Series(ends).max()),
        split_receipts=len(joined), multiline_receipts=int((checks["items"] > 1).sum()),
        reused_id_receipts=int(checks["transaction_id"].duplicated(keep=False).sum()),
        conflicting_times=int((~same_time).sum()),
        conflicting_sums=int((~same_sum & checks["amount"].notna()).sum()),
    )

    # Для визита нужна надёжная дата. Для среднего чека нужна ещё и положительная сумма.
    checks["amount"] = checks["amount"].where(same_sum)
    checks = checks.loc[same_time, ["client_id", "first_time", "amount", "spent", "red"]]
    spent, red = checks["spent"], checks["red"]
    audit.update(
        labeled_valid_receipts=len(checks),
        zero_sum_receipts=int((checks["amount"] == 0).sum()),
        positive_sum_receipts=int((checks["amount"] > 0).sum()),
        receipt_redemption_comparison={
            "both": int((spent & red).sum()),
            "negative_points_only": int((spent & ~red).sum()),
            "positive_sum_only": int((~spent & red).sum()),
            "neither": int((~spent & ~red).sum()),
        },
    )
    checks["amount"] = checks["amount"].where(checks["amount"] > 0)
    return checks, audit


def _visit_features(checks, train_ids):
    """Для частоты и интервалов несколько чеков за один день считаем одним визитом."""
    visits = checks[["client_id"]].assign(day=checks["first_time"].dt.normalize())
    visits = visits.drop_duplicates().sort_values(["client_id", "day"])
    clients = visits.groupby("client_id")
    visits["gap"] = clients["day"].diff().dt.days

    features = pd.DataFrame(index=train_ids)
    features["recency"] = (DAY - clients["day"].max()).dt.days
    features["frequency"] = clients.size().reindex(train_ids, fill_value=0)
    features["monetary"] = checks.groupby("client_id")["amount"].mean()

    # Два визита дают один интервал. Для разброса нужно хотя бы два интервала.
    q = clients["gap"].quantile([0.25, 0.5, 0.75]).unstack()
    features["median_gap"] = q[0.5]
    features["gap_iqr"] = (q[0.75] - q[0.25]).where(features["frequency"] >= 3)
    features["relative_gap"] = features["recency"] / features["median_gap"]
    return features


def _card_features(cards, checks):
    """Чек подтверждает факт списания, но первое списание могло быть до начала истории."""
    issue = pd.to_datetime(cards["first_issue_date"], errors="coerce")
    redeem = pd.to_datetime(cards["first_redeem_date"], errors="coerce")
    valid_issue = issue <= CUTOFF
    conflict = redeem < issue
    unreadable = redeem.isna() & cards["first_redeem_date"].notna()
    reliable = valid_issue & ~conflict & ~unreadable
    redeemed = reliable & (redeem <= CUTOFF)
    first_spent = checks.loc[checks["spent"]].groupby("client_id")["first_time"].min()
    first_spent = first_spent.reindex(cards.index)
    confirmed = first_spent.notna()
    age = cards["age"]

    features = pd.DataFrame(index=cards.index)
    features["card_tenure_days"] = (DAY - issue.where(valid_issue).dt.normalize()).dt.days
    features["first_redeem_recency_days"] = (DAY - redeem.where(redeemed).dt.normalize()).dt.days
    features["redeemed_by_cutoff"] = redeemed.astype(float).where(reliable)
    features.loc[confirmed, "redeemed_by_cutoff"] = 1
    features["age_clean"] = age.where(age.between(18, 100))

    same_day = issue.dt.normalize() == redeem.dt.normalize()
    three_hours = (redeem - first_spent) == pd.Timedelta(hours=3)
    audit = dict(
        invalid_issue_dates=int((~valid_issue).sum()),
        unparseable_redeem_dates=int(unreadable.sum()),
        registry_redeem_after_cutoff=int((redeem > CUTOFF).sum()),
        registry_redeem_empty=int(cards["first_redeem_date"].isna().sum()),
        registry_date_conflicts=int(conflict.sum()),
        conflicts_same_calendar_day=int((conflict & same_day).sum()),
        conflicts_confirmed_by_receipt=int((conflict & confirmed).sum()),
        conflicts_left_unknown=int((conflict & ~confirmed).sum()),
        confirmed_by_receipt=int(confirmed.sum()),
        first_receipt_spent_exactly_3h_earlier=int((redeemed & three_hours).sum()),
        age_min=int(age.min()), age_max=int(age.max()), age_missing=int(age.isna().sum()),
        age_out_of_range=int((age.notna() & ~age.between(18, 100)).sum()),
    )
    return features, audit


def load_data(archive=None):
    """Собрать таблицу размеченных клиентов из ZIP и вернуть её вместе с результатами проверок."""
    with ZipFile(_archive_path(archive)) as zip_file:
        print("Собираем чеки по клиентам. Это займёт несколько минут.", flush=True)
        train = _client_table(zip_file, "uplift_train", ["treatment_flg", "target"])
        test = _client_table(zip_file, "uplift_test", [])
        cards = _client_table(zip_file, "clients", ["first_issue_date", "first_redeem_date", "age"])
        overlap = len(train.index.intersection(test.index))
        if overlap or not train.index.union(test.index).equals(cards.index.sort_values()):
            raise ValueError("Списки train и test пересекаются или расходятся со справочником.")
        checks, audit = _read_receipts(zip_file, train.index)

    if audit["datetime_max"] != str(CUTOFF):
        raise ValueError("Дата последнего чека отличается от даты среза.")
    visits = _visit_features(checks, train.index)
    card, card_audit = _card_features(cards.loc[train.index], checks)
    data = train.join(visits).join(card).reset_index()
    if len(data) != 200_039 or not data["client_id"].is_unique:
        raise ValueError("Ожидалось 200 039 уникальных клиентов.")
    if not data["client_id"].str.fullmatch("[0-9a-f]{10}").all():
        raise ValueError("Некорректный идентификатор клиента.")
    if not data[["target", "treatment_flg"]].isin([0, 1]).all().all():
        raise ValueError("Назначение SMS и ответ должны быть бинарными.")
    if not data["redeemed_by_cutoff"].dropna().isin([0, 1]).all():
        raise ValueError("Некорректный признак списания баллов.")
    if np.isinf(data[FEATURES]).any().any() or (data[FEATURES] < 0).any().any():
        raise ValueError("В признаках встретились бесконечные или отрицательные значения.")

    audit.update(
        **card_audit, source_sha256=ARCHIVE_SHA256, cutoff=str(CUTOFF),
        registry_clients=len(cards), labeled_clients=len(train), competition_clients=len(test),
        train_test_client_overlap=overlap, visit_days=int(visits["frequency"].sum()),
        clients_with_one_visit=int((visits["frequency"] == 1).sum()),
        clients_with_two_visits=int((visits["frequency"] == 2).sum()),
        missing_features=data[FEATURES].isna().sum().to_dict(),
    )
    return data, audit

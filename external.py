"""Frozen external evaluation. No fitting on incoming labels."""

import hashlib
import json
import urllib.request
from io import BytesIO

import numpy as np
import pandas as pd

import core
import ecommerce as ec
from validation import reliability

URL = "https://www.kaggle.com/api/v1/datasets/download/surajbhandari527/ecommerce-churn-data-for-churn-prediction-models"


def example():
    with urllib.request.urlopen(URL, timeout=40) as response:
        raw = response.read()
    if (
        hashlib.sha256(raw).hexdigest()
        != "b3059d2c2b31d5eae394389d0fdd9843684a5557003072886787bc9edd1bb8af"
    ):
        raise ValueError("Bản Kaggle đã thay đổi. Kiểm tra lại trước khi dùng.")
    return core.clean(pd.read_csv(BytesIO(raw), compression="zip"))


def prepare(bundle, d, commerce):
    d = d.copy()
    names = {s.lower(): s for s in [bundle["key"], bundle["target"], *bundle["train"]]}
    if commerce:
        names.update(
            hoursspentonapp="HourSpendOnApp",
            numberofdevicesregistered="NumberOfDeviceRegistered",
        )
    d = d.rename(columns={col: names.get(col.lower(), col) for col in d})
    if d.columns.duplicated().any():
        raise ValueError("Hai cột cùng ánh xạ vào một biến")
    if commerce:
        if "PreferredLoginDevice" in d:
            d["PreferredLoginDevice"] = d.PreferredLoginDevice.replace(
                {"Desktop": "Computer", "Mobile": "Mobile Phone"}
            )
        d = ec.prepare(d)
    key = bundle["key"]
    if key not in d:
        raise ValueError("Cần mã khách hàng " + key)
    excluded = d[key].isna() | d[key].duplicated(False)
    d = d[~excluded].reset_index(drop=True)
    if d.empty:
        raise ValueError("Không có mã duy nhất hợp lệ")
    missing = [col for col in bundle["train"] if col not in d or d[col].isna().all()]
    if len(missing) == len(bundle["train"]):
        raise ValueError("Không có biến tương thích")
    for col in missing:
        d[col] = np.nan
    return d, missing, int(excluded.sum())


def labels(col, pos):
    def norm(v):
        s = str(v).strip().lower()
        return {
            "1.0": "1",
            "0.0": "0",
            "true": "1",
            "false": "0",
            "yes": "1",
            "no": "0",
        }.get(s, s)

    v = col.map(norm)
    if col.isna().any() or v.nunique() != 2 or norm(pos) not in set(v):
        raise ValueError("Cần hai lớp đầy đủ và cùng nhãn dương với dữ liệu huấn luyện")
    return v.eq(norm(pos)).astype(int).to_numpy()


def evaluate(b, d):
    x = core.align(b, d)
    p = b["model"].predict_proba(x)[:, 1]
    y = labels(d[b["target"]], b["pos"])
    return dict(
        n=len(y),
        positives=int(y.sum()),
        threshold=b["report"]["threshold"],
        **core.scores(y, p, b["report"]["threshold"], 100),
        Brier=reliability(y, p)["Brier"],
        ECE=reliability(y, p)["ECE"],
    )


if __name__ == "__main__":
    import sys

    import portable

    reduced = "--portable" in sys.argv
    raw = example()
    study = []
    for seed in (42, 7, 19, 73, 101):
        b = (portable if reduced else ec).train(fast=True, seed=seed)
        d, missing, excluded = prepare(b, raw, True)
        study.append(
            dict(seed=seed, internal=b["report"]["test"], external=evaluate(b, d))
        )
    (
        core.ROOT / ("reports/transfer11.json" if reduced else "reports/transfer.json")
    ).write_text(
        json.dumps(dict(excluded=excluded, missing=missing, runs=study), indent=2)
    )

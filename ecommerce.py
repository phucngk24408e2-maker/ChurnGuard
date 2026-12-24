"""Optional Kaggle experiment for the IRM e-commerce case study."""

import hashlib
import json
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import core

URL = "https://www.kaggle.com/api/v1/datasets/download/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction"
DIGEST = "db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d"


def load():
    path = core.ROOT / "data/ecommerce.xlsx"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=40) as resp:
            payload = zipfile.ZipFile(BytesIO(resp.read())).read(
                "E Commerce Dataset.xlsx"
            )
        if hashlib.sha256(payload).hexdigest() != DIGEST:
            raise ValueError("Tệp Kaggle đã thay đổi.")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Sai phiên bản dữ liệu Kaggle")
    return core.clean(pd.read_excel(path, sheet_name="E Comm"))


def prepare(d):
    # Sensitivity analysis only. Equal observations can belong to different people.
    out = d.copy()
    for col, values in {
        "PreferredLoginDevice": {"Phone": "Mobile Phone"},
        "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
        "PreferedOrderCat": {"Mobile": "Mobile Phone"},
    }.items():
        if col in out:
            out[col] = out[col].replace(values)
    return out


def segment(d):
    days = d["DaySinceLastOrder"]
    orders = d["OrderCount"]
    result = pd.DataFrame(index=d.index)
    result["group"] = np.select(
        [
            days.isna() | orders.isna(),
            days >= 7,
            (days <= 3) & (orders >= 4),
            days <= 3,
        ],
        ["Thiếu dữ liệu", "Gián đoạn", "Thường xuyên", "Tiềm năng"],
        default="Thông thường",
    )
    result["action"] = result.group.map(
        {
            "Thiếu dữ liệu": "Xác minh lịch sử đơn",
            "Gián đoạn": "Hỏi lý do ngừng mua",
            "Thường xuyên": "Mời dùng quyền lợi thành viên",
            "Tiềm năng": "Gợi ý đơn tiếp theo",
            "Thông thường": "Nhắc mua theo chu kỳ",
        }
    )
    if "Complain" in d:
        result.loc[d.Complain.eq(1), "action"] = "Ưu tiên giải quyết khiếu nại"
    return result


def train(fast=False, seed=42):
    raw = load()
    df = prepare(raw)
    f = [
        "Tenure",
        "PreferredLoginDevice",
        "CityTier",
        "WarehouseToHome",
        "PreferredPaymentMode",
        "HourSpendOnApp",
        "NumberOfDeviceRegistered",
        "PreferedOrderCat",
        "SatisfactionScore",
        "Complain",
        "OrderAmountHikeFromlastYear",
        "CouponUsed",
        "OrderCount",
        "DaySinceLastOrder",
        "CashbackAmount",
    ]
    preset = (
        json.loads((core.ROOT / "reports/ecommerce.json").read_text()) if fast else None
    )
    b = core.fit(df, "Churn", "CustomerID", 1, f, preset=preset, seed=seed)
    b["report"]["audit"] = dict(
        raw=len(raw),
        same_except_id=int(raw.drop(columns="CustomerID").duplicated().sum()),
        profiles=len(df[f].drop_duplicates()),
        churn_raw=int(raw.Churn.sum()),
        churn_kept=int(df.Churn.sum()),
    )
    return b


if __name__ == "__main__":
    b = train()
    out = Path(__file__).parent / "reports"
    out.mkdir(exist_ok=True)
    (out / "ecommerce.json").write_text(json.dumps(b["report"], indent=2))
    joblib.dump(b, out / "ecommerce.joblib", compress=3)

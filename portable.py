"""Fixed reduced schema for scoring files without the four commerce variables."""

import json

import core
import ecommerce

FEATURES = [
    "Tenure",
    "PreferredLoginDevice",
    "CityTier",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "Complain",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]
PATH = core.ROOT / "reports/portable.json"


def train(fast=False, seed=42):
    d = ecommerce.prepare(ecommerce.load())
    return core.fit(
        d,
        "Churn",
        "CustomerID",
        1,
        FEATURES,
        preset=json.loads(PATH.read_text()) if fast else None,
        seed=seed,
    )


if __name__ == "__main__":
    b = train()
    PATH.write_text(json.dumps(b["report"], indent=2))

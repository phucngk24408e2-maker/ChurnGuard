import numpy as np
import pandas as pd
import pytest

import core as cg


@pytest.fixture
def data():
    rng = np.random.default_rng(9)
    return pd.DataFrame(
        dict(
            ID=range(150),
            Exited=[0, 1] * 75,
            Amount=rng.normal(size=150),
            Plan=["a", "b", np.nan] * 50,
            ChurnReason=["none", "loss"] * 75,
        )
    )


def test_split(data):
    d, y, tr, ca, va, te = cg.split(data, "Exited", "ID", 1)
    assert (
        len(set(tr) | set(ca) | set(va) | set(te))
        == len(data)
        == len(tr) + len(ca) + len(va) + len(te)
    )
    assert cg.advice(d, "Exited", "ID")["ChurnReason"] != "Đề xuất"
    with pytest.raises(ValueError):
        cg.split(d.assign(ID=1), "Exited", "ID", 1)
    with pytest.raises(ValueError):
        cg.fit(d, "Exited", "ID", 1, ["ChurnReason"])


def test_ranking():
    m = cg.scores([1, 0, 1, 0], [0.8, 0.5, 0.4, 0.1], 0.5, 2)
    assert m["Hits"] == 1 and m["Recall"] == 0.5 and m["FP"] == 1 and m["Lift"] == 1


@pytest.mark.parametrize("name", cg.NAMES)
def test_fit_and_explain(data, name):
    b = cg.fit(data, "Exited", "ID", 1, ["Amount", "Plan"], [name])
    x = cg.align(b, data.iloc[:1].assign(Plan="unknown"))
    assert 0 <= b["model"].predict_proba(x)[0, 1] <= 1
    assert np.isfinite(cg.local(b, x)).all()
    assert cg.drift(b, b["train"])["Độ lệch TV"].sum() == 0
    with pytest.raises(ValueError):
        cg.align(b, data[["ID"]])


def test_segments():
    import ecommerce

    rows = pd.DataFrame(
        {
            "DaySinceLastOrder": [1, 9, 1, 4, np.nan],
            "OrderCount": [4, 3, 1, 2, 1],
            "Complain": [1, 0, 0, 0, 0],
        }
    )
    result = ecommerce.segment(rows)
    assert result.group.tolist() == [
        "Thường xuyên",
        "Gián đoạn",
        "Tiềm năng",
        "Thông thường",
        "Thiếu dữ liệu",
    ]
    assert "khiếu nại" in result.action[0]


def test_group_cv():
    x = pd.DataFrame({"value": np.repeat(np.arange(120), 2)})
    y = x.value % 2
    tr, ca, va, te, folds = cg.grouped(y, x)

    def separated(a, b):
        assert set(x.value.iloc[a]).isdisjoint(x.value.iloc[b])

    for ix in (tr, va, te):
        separated(ix, ca)
    separated(tr, va)
    separated(tr, te)
    separated(va, te)
    for a, b in folds:
        separated(tr[a], tr[b])

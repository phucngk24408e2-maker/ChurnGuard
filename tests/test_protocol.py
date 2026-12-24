import json
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
import core
import ecommerce as ec
from validation import chronological, identify, policy, reliability


def test_calendar():
    days = pd.Series(pd.date_range("2020-01-01", periods=650))
    x = pd.DataFrame({"a": np.arange(650)})
    x.iloc[-1] = x.iloc[0]
    tr, ca, va, te, folds, info = chronological(
        x, x.index.to_series() % 2, x.index, days, 7
    )
    assert info["overlap"] == 0 and 0 not in tr and 649 in te
    for a, b in [(tr, ca), (ca, va), (va, te)] + [(tr[i], tr[j]) for i, j in folds]:
        assert days[a].max() + pd.Timedelta(days=7) < days[b].min()


def test_near():
    x = pd.DataFrame(np.ones((3, 6)))
    x[0] = [100.0, 100.01, 110.0]
    g, q = identify(x, x.index)
    assert q["near"] == 1 and g[0] == g[1] != g[2]


def test_policy():
    a = [1, 1, 0, 1]
    p = np.array([0.9, 0.9, 0.5, 0.3])
    for budget in [0, 10, 20, 99]:
        df, best = policy(a, p, 100, 10, budget, 0.5)
        assert best.spend <= budget and best.net >= 0 and 1 not in df.K.values
        assert (p >= best.threshold).sum() == best.K
    assert policy(a, p, 100, 10, 100, 0)[1].K == 0
    assert reliability(a, np.array(a))["Brier"] == 0


def test_one_source():
    d = ec.prepare(ec.load())
    assert len(d) == d.CustomerID.nunique() == 5630
    assert d.Churn.sum() == 948
    assert set(ec.FEATURES).isdisjoint(
        {"CustomerID", "Churn", "Gender", "MaritalStatus", "NumberOfAddress"}
    )
    tr, ca, va, te, folds, info = core.partition(d[ec.FEATURES], d.Churn, d.CustomerID)
    assert sorted(np.concatenate([tr, ca, va, te])) == list(range(5630))
    assert info["overlap"] == 0 and info["pairs"] == 2815
    for ix in [tr, ca, va, te] + [tr[j] for fold in folds for j in fold]:
        assert set(ix) == set((ix + 2815) % 5630)


def test_leak():
    d = pd.DataFrame(
        dict(ID=range(300), value=np.arange(300), Y=[1, 0] * 150, alias=[0, 1] * 150)
    )
    with pytest.raises(ValueError, match="đảo nhãn"):
        core.fit(d, "Y", "ID", 1, ["value", "alias"])


def test_reports():
    r = json.loads((core.ROOT / "reports/ecommerce.json").read_text())
    assert r["audit"]["sha256"] == ec.DIGEST
    assert r["features"] == ec.FEATURES
    assert r["quality"]["overlap"] == 0 and len(r["grid"]) == 37
    assert r["leaderboard"][0]["CV_AP"] == max(row["CV_AP"] for row in r["grid"])
    assert sum(r["sizes"]) == 5630 and sum(r["positives"]) == 948
    assert all(len(row["folds"]) == 5 for row in r["grid"])
    assert r["calibrated"]
    b = ec.train(fast=True)
    for key in ["TP", "FP", "TN", "FN", "Hits"]:
        assert b["report"]["test"][key] == r["test"][key]
    assert b["report"]["threshold"] == pytest.approx(r["threshold"])


def test_upload_and_budget():
    t = AppTest.from_file(str(core.ROOT / "app.py"), default_timeout=150).run()
    t.radio[0].set_value("Ngân sách").run()
    next(w for w in t.number_input if w.label == "Tổng ngân sách").set_value(0).run()
    assert t.metric[0].value == "0" and not t.exception
    t.radio[0].set_value("Dự đoán").run()
    b = t.session_state["bundle"]
    data = b["val"].head(120)
    t.file_uploader[0].upload("test.csv", data.to_csv(index=False).encode()).run()
    assert not t.error and not t.exception
    assert t.session_state["bundle"]["version"] == b["version"]
    assert t.session_state["bundle"]["report"]["test"] == b["report"]["test"]


def test_intervals_on_whole_groups():
    from validation import intervals

    result = intervals([0, 1, 0, 1], np.array([0.2, 0.8, 0.1, 0.9]), 0.5, [0, 0, 1, 1])
    assert result["F1"] == [1.0, 1.0]
    r = json.loads((core.ROOT / "reports/ecommerce.json").read_text())
    for key, (low, high) in r["test_intervals"].items():
        assert 0 <= low <= r["test"][key] <= high <= 1

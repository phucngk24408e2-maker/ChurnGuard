import json
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
import core
import external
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


def test_labels_and_missing():
    b = dict(
        train=pd.DataFrame(columns=["HourSpendOnApp", "CouponUsed"]),
        key="ID",
        target="Churn",
    )
    x = pd.DataFrame(dict(ID=[1, 1, 3], HoursSpentOnApp=[2, 3, 4]))
    d, m, n = external.prepare(b, x, True)
    assert n == 2 and m == ["CouponUsed"] and d.HourSpendOnApp.iloc[0] == 4
    assert list(external.labels(pd.Series(["No", "Yes"]), "1")) == [0, 1]
    with pytest.raises(ValueError):
        external.labels(pd.Series([1, 1]), "1")


def test_leak():
    d = pd.DataFrame(
        dict(ID=range(300), value=np.arange(300), Y=[1, 0] * 150, alias=[0, 1] * 150)
    )
    with pytest.raises(ValueError, match="đảo nhãn"):
        core.fit(d, "Y", "ID", 1, ["value", "alias"])


def test_reports():
    for f in ["metrics", "ecommerce", "portable"]:
        r = json.loads((core.ROOT / f"reports/{f}.json").read_text())
        assert r["quality"]["overlap"] == 0 and len(r["grid"]) == 17
        assert r["leaderboard"][0]["CV_AP"] == max(row["CV_AP"] for row in r["grid"])
        if f != "metrics":
            assert r["quality"]["pairs"] == 2815 and sum(r["sizes"]) == 5630
        assert r["calibrated"]


def test_upload_and_budget():
    t = AppTest.from_file(str(core.ROOT / "app.py"), default_timeout=150).run()
    t.radio[0].set_value("Ngân sách").run()
    next(w for w in t.number_input if w.label == "Tổng ngân sách").set_value(0).run()
    assert t.metric[0].value == "0" and not t.exception
    t.radio[0].set_value("Kiểm tra ngoài").run()
    b = t.session_state["bundle"]
    data = b["val"].head(120)
    t.file_uploader[0].upload("test.csv", data.to_csv(index=False).encode()).run()
    assert not t.error and not t.exception
    assert t.metric[2].label == "F1" and t.warning

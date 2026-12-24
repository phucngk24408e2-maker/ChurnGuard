from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_pages():
    t = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=180).run()
    assert not t.exception and not t.error
    for label in t.radio[0].options:
        t.radio[0].set_value(label).run()
        assert not t.exception and not t.error, label


def test_kaggle_if_downloaded():
    import pytest

    if not Path("reports/ecommerce.joblib").exists():
        pytest.skip("Run python ecommerce.py first")
    t = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=180).run()
    t.radio[0].set_value("Thương mại điện tử").run()
    t.button[0].click().run()
    assert t.session_state["active"] == "Kaggle E-Commerce"
    for label in ["Tổng quan", "Khách hàng", "Dự đoán", "Thương mại điện tử"]:
        t.radio[0].set_value(label).run()
        assert not t.error and not t.exception


def test_dashboard_groups():
    t = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=180).run()
    bundle = t.session_state["bundle"]
    import numpy as np

    from core import cohorts

    subsets, groups = cohorts(bundle)
    assert groups[0]["sum"][100] == bundle["report"]["validation"]["Hits"]
    assert len(groups) > 1
    for (name, ix), g in zip(subsets, groups):
        assert name == g["name"]
        assert len(ix) == sum(g["bins"]) == len(g["sum"]) - 1
        assert np.all(np.diff(bundle["p"][ix]) <= 0)
        assert np.array_equal(np.cumsum(bundle["y"][ix]), g["sum"][1:])

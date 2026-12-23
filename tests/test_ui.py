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

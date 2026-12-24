from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_pages():
    t = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=180).run()
    assert not t.exception and not t.error
    for label in t.radio[0].options:
        t.radio[0].set_value(label).run()
        assert not t.exception and not t.error, label


def test_single_source_and_experiment():
    t = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=180).run()
    assert t.session_state["active"] == "Kaggle E-Commerce"
    assert "Kiểm tra ngoài" not in t.radio[0].options
    t.radio[0].set_value("Dữ liệu").run()
    assert not t.file_uploader
    original = t.session_state["bundle"]
    t.radio[0].set_value("Huấn luyện").run()
    t.multiselect[0].set_value(["Logistic Regression"])
    t.checkbox[0].check().run()
    t.button[0].click().run()
    assert not t.error and not t.exception
    alt = t.session_state["bundle"]
    assert (
        alt["report"]["test"] is None
        and alt["report"]["calibration_split"] == "validation"
    )
    assert alt["train"].index.equals(original["train"].index)
    assert alt["val"].index.equals(original["val"].index)
    for label in ["Đánh giá", "Kiểm định", "Huấn luyện"]:
        t.radio[0].set_value(label).run()
        assert not t.exception and not t.error
    t.button[0].click().run()
    assert t.session_state["bundle"]["version"] == original["version"]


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

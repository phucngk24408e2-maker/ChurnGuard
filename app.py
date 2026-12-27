import json
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

import core as cg
import ecommerce as ec
from validation import policy

st.set_page_config(page_title="ChurnGuard", layout="wide", page_icon="🛡️")
st.html("""<style>
.stMainBlockContainer{padding:4rem 2.1rem 2rem;max-width:1650px}
[data-testid="stSidebar"]{width:252px!important;min-width:252px!important;background:linear-gradient(180deg,#102e39,#102630)}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding:1rem 0.4rem}
[data-testid="stSidebar"] [role="radiogroup"]{gap:5px}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;margin:0;padding:8px 8px;border-radius:11px;display:flex;align-items:center;gap:9px;color:#c7dce0}
[data-testid="stSidebar"] [role="radiogroup"] label:has(:checked){background:#204b50;color:#92ffe2}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#274550}
[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:not([data-testid]){display:none}
[data-testid="stSidebar"] [role="radiogroup"] label:has(:focus-visible){outline:2px solid #88e4ca}
[data-testid="stSidebar"] [role="radiogroup"] label p{font-size:14px;color:inherit;white-space:nowrap}
[data-testid="stSidebar"] [role="radiogroup"] label:before{font-family:'Material Symbols Rounded','Material Symbols Outlined';font-size:21px;line-height:1;content:'dashboard'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(2) label:before{content:'database'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(3) label:before{content:'tune'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(4) label:before{content:'model_training'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(5) label:before{content:'monitoring'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(6) label:before{content:'query_stats'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(7) label:before{content:'group'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(8) label:before{content:'storefront'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(9) label:before{content:'fact_check'}
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(10) label:before{content:'savings'}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{font-size:11px;font-weight:700;letter-spacing:1.6px;color:#9dbbc3}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"]{margin:20px 0 10px 10px}
[data-testid="stMain"] [data-testid="stMetric"],.st-key-listing,.st-key-detail{background:white;border-radius:18px;border:1px solid #dfe9e9;padding:18px}
[data-testid="stMain"] [data-testid="stMetricValue"]{color:#007c70}
h1,h2,h3{letter-spacing:-.035em}
.st-key-listing h3,.st-key-detail h3{font-size:20px;padding-top:0}
@media(max-width:700px){.stMainBlockContainer{padding:3.5rem .9rem 1rem}}
</style>""")
S = st.session_state


@st.cache_resource(show_spinner="Đang chuẩn bị mô hình E-Commerce…")
def starter():
    return ec.train(fast=True)


def read(f):
    payload = f.getvalue()
    if len(payload) > 25 * 1024 * 1024:
        raise ValueError("Tệp vượt quá giới hạn 25 MB")
    buf = BytesIO(payload)
    if f.name.lower().endswith(".xlsx"):
        book = pd.ExcelFile(buf)
        sheet = st.selectbox("Trang tính", book.sheet_names, key="sheet" + f.name)
        d = pd.read_excel(book, sheet_name=sheet)
    else:
        d = pd.read_csv(buf, sep=None, engine="python", encoding="utf-8-sig")
    if len(d) > 50000 or len(d.columns) > 150 or d.empty:
        raise ValueError("Hỗ trợ 1–50.000 dòng, tối đa 150 cột")
    return cg.clean(d)


def export(df, title):
    out = df.copy()
    for c in out.select_dtypes(exclude="number"):
        out[c] = out[c].astype("str").str.replace(r"^([=+@\-\t\r])", r"'\1", regex=True)
    st.download_button(
        title,
        out.to_csv(index=False).encode("utf-8-sig"),
        "ChurnGuard-" + b["version"] + ".csv",
        "text/csv",
    )


def bars():
    st.subheader("Mô hình được chọn")
    st.markdown("**:green[" + r["winner"] + "]**")
    st.caption("AP trung bình · 5 lượt kiểm định trên train")
    for row in r["leaderboard"]:
        st.progress(row["CV_AP"], text=f"{row['Model']}   ·   {row['CV_AP']:.2%}")


def chart(x, y, label):
    fig = go.Figure(go.Scatter(x=x, y=y, line_color="#007f70", fill="tozeroy"))
    fig.update_layout(title=label, height=310, margin=dict(t=50, l=20, b=20, r=20))
    st.plotly_chart(fig, width="stretch")


def explain(row):
    aligned = cg.align(b, row)
    raw = b["model"].raw(aligned)[0]
    final = b["model"].predict_proba(aligned)[0, 1]
    st.caption(f"Trước hiệu chỉnh {raw:.2%}   →   Điểm sử dụng {final:.2%}")
    factors = cg.local(b, aligned)
    fig = go.Figure(
        go.Bar(
            y=factors.index[:8][::-1],
            x=factors.values[:8][::-1],
            orientation="h",
            marker_color=[
                "#eb7969" if v > 0 else "#008477" for v in factors.values[:8][::-1]
            ],
        )
    )
    fig.update_layout(height=310, margin=dict(t=8, l=10, b=20, r=20))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "SHAP trước hiệu chỉnh • Dương tăng điểm, âm giảm điểm. Đơn vị "
        + (
            "xác suất"
            if r["winner"] in ("Random Forest", "Extra Trees")
            else "log-odds"
        )
        + ". Đây là đóng góp của mô hình, không chứng minh quan hệ nhân quả."
    )


def overview():
    subsets, groups = cg.cohorts(b)
    markup, script = (
        (cg.ROOT / "orbit.html").read_text(encoding="utf8").split("<script>")
    )
    dashboard = st.components.v2.component(
        "retention_planner",
        html=markup,
        js="export default function({parentElement,data,setStateValue}){"
        + script.split("</script>")[0]
        + "}",
    )
    result = dashboard(
        data=dict(groups=groups, source=S.active),
        key="plan" + b["version"],
        on_choice_change=lambda: None,
    )
    choice = result.choice or {}
    group = max(0, min(int(choice.get("group", 0)), len(groups) - 1))
    groupname, idx = subsets[group]
    k = max(1, min(len(idx), int(choice.get("k", 100))))
    ranked = idx[:k]
    with st.expander("Cách đọc biểu đồ và điểm rủi ro"):
        st.write(
            "Trục ngang là số khách được chọn từ điểm cao xuống thấp. Trục dọc là số người thực sự rời bỏ trong nhóm đã chọn. Bấm vào đường biểu diễn hoặc kéo thanh trượt để thử mức liên hệ khác."
        )
        st.write(
            "Mục tiêu % là tỷ lệ số ca rời bỏ thực tế muốn phát hiện trong nhóm. Số khách tối thiểu được tính trên dữ liệu lịch sử. Xem độ tin cậy của xác suất tại Kiểm định. Các mốc 40% và 70% trên biểu đồ tròn chỉ dùng để phân nhóm, độc lập với ngưỡng cảnh báo của mô hình."
        )
    a, z = st.columns([1.65, 1])
    with a.container(key="listing"):
        st.subheader(f"Danh sách ưu tiên · {k} khách")
        st.caption(f"{groupname}  /  Chọn một dòng để xem lý do xếp hạng.")
        cols = [b["key"]] + [
            c for c in ["OrderCount", "DaySinceLastOrder"] if c in b["train"]
        ]
        table = b["val"][cols].iloc[ranked].reset_index(drop=True)
        table["Điểm rủi ro (%)"] = np.round(p[ranked] * 100, 1)
        disp = table.rename(
            columns={
                b["key"]: "Mã khách",
                "OrderCount": "Số đơn",
                "DaySinceLastOrder": "Ngày từ đơn cuối",
            }
        )
        event = st.dataframe(
            disp,
            key=f"q{b['version']}_{group}_{k}",
            selection_mode="single-row",
            on_select="rerun",
            hide_index=True,
            height=min(320, 40 + 36 * k),
            width="stretch",
            column_config={
                "Điểm rủi ro (%)": st.column_config.ProgressColumn(
                    min_value=0, max_value=100, format="%.1f%%"
                )
            },
        )
        export(table, "Tải danh sách CSV")
    with z.container(key="detail"):
        if event.selection.rows:
            ix = ranked[event.selection.rows[0]]
            st.subheader("Hồ sơ rủi ro")
            st.text(str(b["val"].iloc[ix][b["key"]]) + "  •  " + format(p[ix], ".1%"))
            explain(b["val"].iloc[[ix]])
        else:
            bars()


def dataset():
    st.title("Nguồn dữ liệu")
    st.link_button(
        "Ankit Verma · E-Commerce Customer Churn trên Kaggle",
        "https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction",
    )
    st.write(
        "Một tệp E Commerce Dataset.xlsx · trang E Comm · một dòng mỗi khách. Tất cả các bước học, hiệu chỉnh, chọn ngưỡng và đánh giá đều dùng nguồn này."
    )
    labels = ["Huấn luyện", "Hiệu chỉnh", "Chọn ngưỡng", "Kiểm tra"]
    for col, label, n in zip(st.columns(4), labels, r["sizes"]):
        col.metric(label, f"{n:,}")
    st.dataframe(
        pd.DataFrame(
            {
                "Tập": labels,
                "Số khách": r["sizes"],
                "Rời bỏ": r["positives"],
                "Ở lại": np.subtract(r["sizes"], r["positives"]),
                "Tỷ lệ rời bỏ (%)": np.round(
                    100 * np.divide(r["positives"], r["sizes"]), 2
                ),
            }
        ),
        hide_index=True,
    )
    st.success(
        f"Đã xác minh tệp · {r['quality']['groups']:,} nhóm · {r['quality']['overlap']} nhóm giao nhau."
    )
    st.caption("Mã SHA-256 của tệp đã kiểm tra")
    st.code(ec.DIGEST, language=None)
    st.subheader("Xem trước dữ liệu huấn luyện")
    st.dataframe(b["train"].head(50), hide_index=True)


def studio():
    st.title("Biến đầu vào")
    dt = b["train"]
    st.caption(
        "Khóa 15 biến trước kiểm định để giữ cùng cách chia cho mọi thuật toán. Loại CustomerID, Churn, Gender, MaritalStatus và NumberOfAddress khỏi đầu vào."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Biến": list(dt),
                "Kiểu": [
                    "Số" if pd.api.types.is_numeric_dtype(dt[k]) else "Phân loại"
                    for k in dt
                ],
                "Ô thiếu": dt.isna().sum().to_numpy(),
                "Giá trị riêng": dt.nunique().to_numpy(),
            }
        ),
        hide_index=True,
    )
    st.caption(
        "Thống kê chỉ trên train. Cần xác nhận thời điểm ghi nhận Complain và các biến hành vi trước khi áp dụng dự báo thực."
    )
    with st.expander("Tương quan Pearson · biến số"):
        st.dataframe(dt.select_dtypes("number").corr().round(2))


def training():
    st.title("Huấn luyện")
    st.caption(
        "E-Commerce · 15 biến · Churn = 1. Thử nghiệm trong phiên chỉ dùng train, hiệu chỉnh và validation. Test được giữ cho cấu hình chính thức."
    )
    if r["test"] is None and st.button("Khôi phục mô hình chính thức"):
        S.bundle = starter()
        st.rerun()
    alg = st.multiselect("Thuật toán", cg.NAMES, default=cg.NAMES)
    beta = st.selectbox(
        "Mục tiêu chọn ngưỡng",
        [1, 2, 0.5],
        format_func=lambda t: {
            1: "Cân bằng F1",
            2: "Ưu tiên Recall · F2",
            0.5: "Ưu tiên Precision · F0.5",
        }[t],
    )
    st.info(
        "Khoảng 60% học · 10% hiệu chỉnh · 10% chọn ngưỡng · 20% kiểm tra. Tối đa 37 cấu hình. Chọn theo AP trung bình 5 lượt trên train."
    )
    ok = st.checkbox(
        "Tôi hiểu đây là kiểm định hồi cứu, chưa xác nhận thời điểm phát sinh từng biến."
    )
    if st.button(
        "Huấn luyện và kiểm tra trên validation",
        type="primary",
        disabled=not (ok and alg),
    ):
        status = st.empty()
        bundle = cg.fit(
            ec.prepare(ec.load()),
            "Churn",
            "CustomerID",
            1,
            ec.FEATURES.copy(),
            alg,
            beta,
            lambda name: status.info("Đang chạy " + name),
            final=False,
        )
        S.bundle = bundle
        S.history.append(
            dict(
                data=S.active,
                version=bundle["version"],
                winner=bundle["report"]["winner"],
                AP=bundle["report"]["validation"]["AP"],
            )
        )
        st.rerun()
    st.subheader("Lịch sử trong phiên")
    st.dataframe(pd.DataFrame(S.history), hide_index=True)
    st.download_button(
        "Lưu báo cáo mô hình hiện hành", json.dumps(r, indent=2), "metrics.json"
    )
    buf = BytesIO()
    joblib.dump(
        {k: b[k] for k in ["model", "version", "target", "key", "pos", "report"]},
        buf,
        compress=3,
    )
    st.download_button("Lưu pipeline và ngưỡng", buf.getvalue(), "pipeline.joblib")


def evaluate():
    st.title("Đánh giá mô hình")
    st.caption(
        "Bảng xếp hạng theo AP kiểm định chéo trên train. Thanh trượt chỉ tác động đến validation."
    )
    st.dataframe(board(r["leaderboard"]), hide_index=True)
    th = st.slider(
        "Thử ngưỡng trên validation",
        0.0,
        1.0,
        float(r["threshold"]),
        0.001,
        format="%.3f",
        key="t" + b["version"],
    )
    met = cg.scores(y, p, th, 100)
    for col, n in zip(st.columns(5), ["Precision", "Recall", "F1", "AP", "AUC"]):
        col.metric(n, f"{met[n]:.2%}")
    st.dataframe(
        pd.DataFrame(
            [[met["TN"], met["FP"]], [met["FN"], met["TP"]]],
            index=["Ở lại", "Rời bỏ"],
            columns=["Dự báo ở lại", "Dự báo rời bỏ"],
        )
    )
    a, z = st.columns(2)
    with a:
        chart(*roc_curve(y, p)[:2], "ROC · FPR / TPR")
    with z:
        pr, rc, _ = precision_recall_curve(y, p)
        chart(rc, pr, "Precision–Recall · Recall / Precision")
    if r["test"] is None:
        st.info(
            "Đây là thử nghiệm trên validation. Khôi phục mô hình chính thức trong Huấn luyện để xem báo cáo test."
        )
        return
    st.subheader("Kết quả kiểm tra · mô hình chính thức")
    for col, k in zip(st.columns(4), ["F1", "AP", "AUC", "Accuracy"]):
        col.metric(k + " · test", f"{r['test'][k]:.2%}")

    st.caption(
        f"Ngưỡng đã khóa {r['threshold']:.4f} • không đổi theo thanh trượt. Không dùng test để chọn lại mô hình."
    )
    st.dataframe(pd.DataFrame([r["test"]]), hide_index=True)
    st.subheader("Độ bất định trên test")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Chỉ số": key,
                    "Ước lượng": f"{r['test'][key]:.2%}",
                    "Cận dưới": f"{lo:.2%}",
                    "Cận trên": f"{hi:.2%}",
                }
                for key, (lo, hi) in r["test_intervals"].items()
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Khoảng 95% từ 1.000 lần lấy mẫu lại theo nhóm khách trên test, giữ nguyên mô hình và ngưỡng. Không đo biến động do huấn luyện lại hay thay đổi thời gian."
    )


def customer():
    st.title("Hồ sơ và mô phỏng")
    code = st.selectbox(
        "Chọn mã khách trên validation", b["val"][b["key"]].iloc[order].tolist()
    )
    row = b["val"].loc[b["val"][b["key"]] == code]
    x = cg.align(b, row)
    a, z = st.columns(2)
    with a:
        st.subheader("Điều chỉnh giả định")
        field = st.selectbox("Thay một biến", list(x))
        series = b["train"][field].dropna()
        current = x[field].iloc[0]
        if pd.isna(current):
            current = series.iloc[0]
        if pd.api.types.is_numeric_dtype(series):
            val = st.number_input(field, value=float(current), key=str(code) + field)
        else:
            opts = list(dict.fromkeys([current] + series.tolist()))
            val = st.selectbox(field, opts, key=str(code) + field)
        alt = x.copy()
        alt[field] = val
        orig, new = b["model"].predict_proba(pd.concat([x, alt]))[:, 1]
        st.metric("Điểm gốc", f"{orig:.1%}")
        st.metric(
            "Điểm mô phỏng",
            f"{new:.1%}",
            f"{(new - orig) * 100:+.1f} điểm %",
            delta_color="inverse",
        )
        st.caption(
            "Chỉ là mô phỏng. Cần kiểm tra tính hợp lý khi thay một biến riêng lẻ."
        )
    with z:
        st.subheader("Đóng góp vào điểm gốc")
        explain(row)
    st.dataframe(x, hide_index=True)


def predict():
    st.title("Chấm điểm khách hàng")
    st.caption(
        "Tệp tải lên chỉ dùng để chấm điểm trong phiên. Dữ liệu huấn luyện, test và các chỉ số được giữ nguyên."
    )
    key = b["key"]
    preview = b["val"][[key] + list(b["train"])].iloc[:120].copy()
    export(preview, "Tải tệp ví dụ từ validation")
    f = st.file_uploader("Chọn tệp mới · CSV hoặc Excel", type=["csv", "xlsx"])
    d = read(f) if f else preview
    if not f:
        st.info("Đang minh họa với 120 dòng validation đã ẩn nhãn.")
    if key not in d or d[key].isna().any() or d[key].duplicated().any():
        raise ValueError("Cần cột mã duy nhất " + key)
    d = ec.prepare(d)
    x = cg.align(b, d)
    empty = x.columns[x.isna().all()].tolist()
    if f and empty:
        raise ValueError(
            "Cần bổ sung dữ liệu cho cột trống toàn bộ · " + ", ".join(empty)
        )
    dt = st.date_input("Ngày chốt dữ liệu")
    k = st.number_input("Số khách cần liên hệ", 1, len(x), min(100, len(x)))
    out = d[[key]].copy()
    out["risk"] = b["model"].predict_proba(x)[:, 1]
    out["alert"] = out.risk >= r["threshold"]
    out["missing"] = x.isna().sum(axis=1)
    out["as_of"] = str(dt)
    out["version"] = b["version"]
    out = out.sort_values("risk", ascending=False, kind="stable").head(k)
    out.insert(0, "rank", range(1, len(out) + 1))
    st.dataframe(out, hide_index=True)
    export(out, "Xuất danh sách ưu tiên")
    a, z = st.columns(2)
    with a:
        ix = st.selectbox(
            "Giải thích điểm khách hàng",
            out.index.tolist(),
            format_func=lambda i: str(out.loc[i, key]),
        )
        explain(d.loc[[ix]])
    with z:
        st.subheader("Thay đổi phân phối")
        st.caption(
            "Khoảng cách TV với train, từ 0 đến 1. Mẫu nhỏ có thể dao động mạnh."
        )
        st.dataframe(cg.drift(b, x), hide_index=True)


def commerce():
    st.title("Thương mại điện tử")
    st.caption("Nghiên cứu IRM · Kaggle E-Commerce Customer Churn · Dữ liệu lịch sử")
    summary = json.loads((cg.ROOT / "reports/ecommerce.json").read_text())
    audit = summary["audit"]
    for col, lbl, val in zip(
        st.columns(3),
        ["Khách ban đầu", "Đã rời bỏ", "Trùng nếu bỏ mã"],
        [audit["raw"], audit["churn_raw"], audit["same_except_id"]],
    ):
        col.metric(lbl, val)
    st.info(
        f"Thử nghiệm giữ tất cả khách và gom {audit['profiles']} hồ sơ phân biệt thành {summary['quality']['groups']} nhóm, gồm {summary['quality']['pairs']} cặp biến đổi. Hai người khác nhau có thể có cùng hành vi. Kết quả chỉ mang tính tham khảo."
    )
    raw = ec.prepare(ec.load())
    st.subheader("Tỷ lệ rời bỏ theo nhóm trên dữ liệu gốc")
    group = st.selectbox(
        "Phân tích theo",
        [
            "CityTier",
            "Complain",
            "SatisfactionScore",
            "PreferredLoginDevice",
            "PreferedOrderCat",
        ],
    )
    stats = raw.groupby(group).Churn.agg(["size", "sum", "mean"])
    stats.columns = ["Khách", "Rời bỏ", "Tỷ lệ"]
    st.dataframe(stats)
    st.subheader("Hàng đợi chăm sóc · validation")
    st.caption(
        "Phân nhóm RF theo số ngày từ đơn gần nhất và số đơn tháng qua. Không có doanh thu thực để tính M. Gợi ý hành động cần được kiểm chứng."
    )
    t = b["val"][["CustomerID", "DaySinceLastOrder", "OrderCount", "Complain"]].copy()
    t["risk"] = p
    t = t.join(ec.segment(t)).sort_values("risk", ascending=False)
    filt = st.selectbox("Nhóm hành vi", ["Tất cả"] + sorted(t.group.unique()))
    if filt != "Tất cả":
        t = t[t.group == filt]
    st.dataframe(t.head(100), hide_index=True)
    export(t.head(100), "Xuất kế hoạch ưu tiên")


def board(rows):
    return pd.DataFrame([{**v, "Params": str(v["Params"])} for v in rows])


def audit_page():
    st.title("Kiểm định mô hình")
    q = r["quality"]
    st.caption(
        "Bốn tập tách theo nhóm · "
        + (
            "Theo thời gian"
            if "cuts" in q
            else "Phân tầng theo nhãn · chưa xác nhận theo thời gian"
        )
    )
    for col, label, n in zip(
        st.columns(4),
        ["Huấn luyện", "Hiệu chỉnh", "Chọn ngưỡng", "Kiểm tra"],
        r["sizes"],
    ):
        col.metric(label, f"{n:,}")
    st.subheader("Kiểm tra trùng lặp")
    st.write(
        f"{q['groups']:,} nhóm · {q['duplicates']} dòng trùng đặc trưng · {q['pairs']} cặp biến đổi · {q['near']} liên kết gần trùng"
    )
    st.success(
        f"{q['overlap']} nhóm giao nhau giữa bốn tập. Nhóm lớn nhất gồm {q['largest']} dòng."
    )
    st.caption(
        "Ghép hồ sơ trùng, kiểm tra sai khác nhỏ ở một biến số và quy luật riêng của tệp thương mại điện tử. Vẫn cần xác nhận thời điểm phát sinh từng biến."
    )
    if "cuts" in q:
        st.write(
            q["cuts"],
            f"Loại {q['excluded']} dòng do trùng nhóm hoặc chưa đủ {q['horizon']} ngày.",
        )
    st.subheader("Xác suất dự báo có sát thực tế?")
    c = r["calibration"]
    if not r["calibrated"]:
        st.warning("Giữ điểm gốc do thiếu mẫu hiệu chỉnh hoặc quan hệ không đồng biến.")
    cols = st.columns(2)
    for col, k in zip(cols, ["Brier", "ECE"]):
        col.metric(
            k + " · " + r["calibration_split"],
            f"{c['final'][k]:.4f}",
            f"{c['final'][k] - c['raw'][k]:+.4f} so với gốc",
            delta_color="inverse",
        )
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Lý tưởng",
        line=dict(dash="dot", color="#8795a3"),
    )
    for key, label, color, symbol in [
        ("raw", "Gốc", "#c86428", "square"),
        ("final", "Sử dụng", "#00796c", "circle"),
    ]:
        df = pd.DataFrame(c[key]["bins"])
        fig.add_scatter(
            x=df.score,
            y=df.rate,
            customdata=df.n,
            name=label,
            mode="lines+markers",
            marker=dict(color=color, symbol=symbol, size=9),
            hovertemplate="%{customdata} hồ sơ · dự báo %{x:.1%} · thực tế %{y:.1%}<extra></extra>",
        )
    fig.update_layout(
        height=345,
        xaxis_title="Điểm trung bình",
        yaxis_title="Tỷ lệ rời bỏ",
        margin=dict(t=15, b=20),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Hiệu chỉnh sigmoid học trên tập riêng. Brier là sai số bình phương trung bình. ECE là chênh lệch tuyệt đối trung bình có trọng số theo 10 khoảng điểm. Cả hai càng thấp càng tốt. Đường chéo thể hiện dự báo khớp tỷ lệ thực."
    )
    st.subheader(f"{len(r['grid'])} cấu hình · chọn theo AP trung bình")
    st.caption(
        "Số ca rời bỏ trong 5 phần đánh giá trên train · "
        + str(q["fold_positives"])
        + ". SD đo độ dao động giữa các phần."
    )
    st.dataframe(
        board(r["grid"]).sort_values("CV_AP", ascending=False), hide_index=True
    )
    st.write(
        "Logistic Regression học log-odds tuyến tính. Random Forest lấy trung bình các cây. Extra Trees thử ngưỡng tách ngẫu nhiên. Gradient Boosting và XGBoost thêm cây tuần tự để giảm sai số. AP đánh giá thứ hạng khi lớp rời bỏ hiếm."
    )
    st.write(
        f"Ngưỡng {r['threshold']:.5f} tối đa hóa F{r['beta']} trên validation. F2 ưu tiên recall, F0.5 ưu tiên precision. Top K là giới hạn số người liên hệ."
    )
    if r["logistic"]:
        st.subheader("Hệ số Logistic Regression · mô hình đối chiếu")
        st.dataframe(pd.DataFrame(r["logistic"]), hide_index=True)
        name = st.selectbox(
            "Diễn giải một biến số", [z["feature"] for z in r["logistic"]]
        )
        z = next(v for v in r["logistic"] if v["feature"] == name)
        if z["OR"] is not None:
            st.info(
                f"Tăng {name} một đơn vị gốc, giữ các biến khác cố định, odds rời bỏ được nhân với {z['OR']:.4g}. Hệ số chuẩn hóa {z['beta']:.4f} chia cho độ lệch chuẩn {z['sd']:.4g} cho hệ số gốc {z['per_unit']:.4g}."
            )
        st.caption(
            "Odds = p / (1 − p). OR là exp(hệ số gốc). Hệ số thuộc mô hình trước hiệu chỉnh. Không suy ra quan hệ nhân quả."
        )


def budget_page():
    st.title("Ngân sách giữ chân")
    st.caption(
        "Mô phỏng trên validation · chi phí tính bằng đồng · các giá trị ban đầu là giả định"
    )
    a, b1 = st.columns(2)
    loss = a.number_input(
        "Giá trị mất khi một khách rời bỏ", 0, 1000000000, 500000, 10000
    )
    cost = b1.number_input("Chi phí mỗi khách được liên hệ", 0, 1000000000, 30000, 1000)
    budget = a.number_input("Tổng ngân sách", 0, 100000000000, 3000000, 100000)
    success = b1.slider("Tỷ lệ giữ thêm trong nhóm sẽ rời bỏ (%)", 0, 100, 20)
    frame, best = policy(y, p, loss, cost, budget, success / 100)
    for col, title, value in zip(
        st.columns(4),
        ["Số liên hệ", "Ngưỡng mô phỏng", "Chi phí", "Lợi ích ròng"],
        [
            int(best.K),
            f"{best.threshold:.5f}" if best.K else "Dừng",
            f"{best.spend:,.0f}",
            f"{best.net:,.0f}",
        ],
    ):
        col.metric(title, value)
    st.write(
        f"Trong {int(best.K)} khách được chọn có {int(best.hits)} ca rời bỏ trong lịch sử. Theo giả định, giữ thêm khoảng {best.hits * success / 100:.1f} khách."
    )
    chart(frame.K, frame.net, "Lợi ích ròng theo số người liên hệ")
    st.caption(
        "Lợi ích ròng = số ca đúng × tỷ lệ giữ thêm × giá trị mất − chi phí liên hệ. So sánh cả phương án không liên hệ. Các khách bằng điểm cùng được chọn hoặc cùng bị loại. Cần thử nghiệm đối chứng để đo hiệu quả thực. Mô phỏng không thay đổi ngưỡng test."
    )
    if best.K:
        ix = np.flatnonzero(p >= best.threshold)
        result = b["val"].iloc[ix][[b["key"]]].copy()
        result["risk"] = p[ix]
        export(result.sort_values("risk", ascending=False), "Tải danh sách mô phỏng")


if S.get("bundle", {}).get("report", {}).get("protocol") != 4:
    try:
        S.bundle = starter()
    except Exception as error:
        st.error("Chưa thể nạp mô hình E-Commerce. " + str(error))
        if st.button("Thử tải lại"):
            st.rerun()
        st.stop()
    S.active = "Kaggle E-Commerce"
    S.history = [
        dict(
            data=S.active,
            version=S.bundle["version"],
            winner=S.bundle["report"]["winner"],
            AP=S.bundle["report"]["validation"]["AP"],
        )
    ]
b = S.bundle
r = b["report"]
y = b["y"]
p = b["p"]
order = np.argsort(-p, kind="stable")
pages = {
    "Tổng quan": overview,
    "Dữ liệu": dataset,
    "Biến đầu vào": studio,
    "Huấn luyện": training,
    "Đánh giá": evaluate,
    "Dự đoán": predict,
    "Khách hàng": customer,
    "Thương mại điện tử": commerce,
    "Kiểm định": audit_page,
    "Ngân sách": budget_page,
}
with st.sidebar:
    st.html(
        """<div style="display:flex;gap:11px;align-items:center;font-weight:750;letter-spacing:-.8px;font-size:23px;color:white;padding:0 0 13px 6px"><span style="font-family:Material Symbols Rounded;font-weight:400;color:#81ebcd;font-size:32px">shield</span>ChurnGuard</div>"""
    )
    page = st.radio("KHÔNG GIAN ML", list(pages))
    st.divider()
    st.caption("MÔ HÌNH ĐANG DÙNG")
    st.write(r["winner"])
    if r["test"] is None:
        st.caption("Thử nghiệm · validation")
    st.caption(S.active + " · v4 · " + b["version"])
try:
    pages[page]()
except (ValueError, KeyError, TypeError, ImportError, OSError) as err:
    st.error("Không thể xử lý. " + str(err))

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

st.set_page_config(page_title="ChurnGuard", layout="wide", page_icon="🛡️")
st.html("""<style>
.stMainBlockContainer{padding:4rem 2.1rem 2rem;max-width:1650px}
[data-testid="stSidebar"]{width:252px!important;min-width:252px!important;background:linear-gradient(180deg,#102e39,#102630)}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding:1rem 0.4rem}
[data-testid="stSidebar"] [role="radiogroup"]{gap:5px}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;margin:0;padding:12px 8px;border-radius:11px;display:flex;align-items:center;gap:9px;color:#c7dce0}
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
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{font-size:11px;font-weight:700;letter-spacing:1.6px;color:#9dbbc3}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"]{margin:20px 0 10px 10px}
[data-testid="stMain"] [data-testid="stMetric"],.st-key-listing,.st-key-detail{background:white;border-radius:18px;border:1px solid #dfe9e9;padding:18px}
[data-testid="stMain"] [data-testid="stMetricValue"]{color:#007c70}
h1,h2,h3{letter-spacing:-.035em}
.st-key-listing h3,.st-key-detail h3{font-size:20px;padding-top:0}
@media(max-width:700px){.stMainBlockContainer{padding:3.5rem .9rem 1rem}}
</style>""")
S = st.session_state


@st.cache_resource(show_spinner="Đang chuẩn bị mô hình IBM Telco…")
def starter():
    path = cg.ROOT / "reports/demo.joblib"
    return joblib.load(path) if path.exists() else cg.demo()


def read(f):
    buf = BytesIO(f.getvalue())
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
    st.caption("Average Precision trên validation")
    for row in r["leaderboard"]:
        st.progress(row["Val_AP"], text=f"{row['Model']}   ·   {row['Val_AP']:.2%}")


def chart(x, y, label):
    fig = go.Figure(go.Scatter(x=x, y=y, line_color="#007f70", fill="tozeroy"))
    fig.update_layout(title=label, height=310, margin=dict(t=50, l=20, b=20, r=20))
    st.plotly_chart(fig, width="stretch")


def explain(row):
    factors = cg.local(b, cg.align(b, row))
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
        "SHAP • Đỏ làm tăng, xanh làm giảm điểm. Đơn vị "
        + ("xác suất" if r["winner"] == "Random Forest" else "log-odds")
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
            "Mục tiêu % là tỷ lệ số ca rời bỏ thực tế muốn phát hiện trong nhóm. Số khách tối thiểu được tính trên dữ liệu lịch sử. Điểm rủi ro chưa hiệu chuẩn. Các mốc 40% và 70% trên biểu đồ tròn chỉ dùng để phân nhóm, độc lập với ngưỡng cảnh báo của mô hình."
        )
    a, z = st.columns([1.65, 1])
    with a.container(key="listing"):
        st.subheader(f"Danh sách ưu tiên · {k} khách")
        st.caption(f"{groupname}  /  Chọn một dòng để xem lý do xếp hạng.")
        cols = [b["key"]] + [
            c
            for c in ["Contract", "MonthlyCharges", "OrderCount", "DaySinceLastOrder"]
            if c in b["train"]
        ]
        table = b["val"][cols].iloc[ranked].reset_index(drop=True)
        table["Điểm rủi ro (%)"] = np.round(p[ranked] * 100, 1)
        disp = table.rename(
            columns={
                b["key"]: "Mã khách",
                "Contract": "Hợp đồng",
                "MonthlyCharges": "Phí tháng ($)",
                "OrderCount": "Số đơn",
                "DaySinceLastOrder": "Ngày từ đơn cuối",
            }
        )
        if "Hợp đồng" in disp:
            disp["Hợp đồng"] = disp["Hợp đồng"].replace(
                {
                    "Month-to-month": "Theo tháng",
                    "One year": "1 năm",
                    "Two year": "2 năm",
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
    st.title("Dữ liệu huấn luyện")
    st.caption(
        "Một dòng mỗi khách hàng, nhãn nhị phân. Chỉ dùng dữ liệu đã có tại thời điểm dự báo."
    )
    f = st.file_uploader("Chọn CSV UTF-8 hoặc Excel", type=["csv", "xlsx"])
    d = read(f) if f else cg.sample()
    for col, label, v in zip(
        st.columns(4),
        ["Số dòng", "Số cột", "Ô thiếu", "Dòng trùng"],
        [len(d), len(d.columns), d.isna().sum().sum(), d.duplicated().sum()],
    ):
        col.metric(label, int(v))
    st.dataframe(d.head(50), hide_index=True)
    cols = list(d)
    a, c, e = st.columns(3)
    target = a.selectbox(
        "Nhãn",
        cols,
        index=next(
            (
                i
                for i, n in enumerate(cols)
                if n.lower() in ["churn", "exited", "attrition", "churned"]
            ),
            len(cols) - 1,
        ),
    )
    key = c.selectbox(
        "Mã khách hàng",
        cols,
        index=next((i for i, n in enumerate(cols) if n.lower().endswith("id")), 0),
    )
    vals = d[target].dropna().unique().tolist()
    if len(vals) != 2:
        st.warning("Hãy chọn nhãn có đúng hai giá trị.")
        return
    pos = e.selectbox(
        "Giá trị rời bỏ",
        vals,
        index=next(
            (
                i
                for i, n in enumerate(vals)
                if str(n).lower() in ["yes", "1", "true", "1.0"]
            ),
            0,
        ),
    )
    if st.button("Kiểm tra và dùng dữ liệu", type="primary"):
        clean, y0, tr, _, _ = cg.split(d, target, key, pos)
        rec = cg.advice(clean.loc[tr], target, key)
        S.source = (clean, target, key, pos, f.name if f else "IBM Telco")
        S.features = [c for c, v in rec.items() if v == "Đề xuất"]
        S.pop("studio", None)
        st.success(
            "Đã chuẩn bị dữ liệu. Mở Chọn biến để xác nhận. Mô hình hiện tại được giữ đến khi huấn luyện xong."
        )


def studio():
    st.title("Chọn biến")
    d, target, key, pos, label = S.source
    st.caption(label + " · Chỉ kiểm tra thống kê trên train")
    tr = cg.split(d, target, key, pos)[2]
    dt = d.loc[tr]
    rec = cg.advice(dt, target, key)
    st.dataframe(
        pd.DataFrame(
            {
                "Biến": list(rec),
                "Nhận xét": rec.values(),
                "Ô thiếu": dt.isna().sum().values,
                "Giá trị riêng": dt.nunique().values,
            }
        ),
        hide_index=True,
    )
    features = st.multiselect(
        "Biến đưa vào mô hình",
        [n for n, v in rec.items() if v == "Đề xuất"],
        default=S.features,
        key="studio",
    )
    if st.button("Lưu lựa chọn", disabled=not features):
        S.features = features
        st.success("Đã lưu. Mở Huấn luyện để chạy.")
    num = dt[features].select_dtypes("number")
    if len(num.columns) > 1:
        with st.expander("Tương quan Pearson"):
            st.dataframe(num.corr().round(2))


def training():
    st.title("Huấn luyện")
    d, target, key, pos, label = S.source
    st.write(f"{label} · {len(S.features)} biến · {target} = {pos}")
    st.write(", ".join(S.features))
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
        "64% train · 16% validation · 20% test. Mỗi thuật toán thử hai cấu hình với 3-fold CV. Chọn theo AP validation."
    )
    ok = st.checkbox("Tôi đã loại các biến chỉ xuất hiện sau khi khách rời bỏ.")
    if st.button(
        "Huấn luyện và đánh giá",
        type="primary",
        disabled=not (ok and alg and S.features),
    ):
        status = st.empty()
        bundle = cg.fit(
            d,
            target,
            key,
            pos,
            S.features,
            alg,
            beta,
            lambda name: status.info("Đang chạy " + name),
            group_profiles=label == "Kaggle E-Commerce",
        )
        S.bundle = bundle
        S.active = label
        S.history.append(
            dict(
                data=label,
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
    st.dataframe(pd.DataFrame(r["leaderboard"]), hide_index=True)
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
    st.subheader("Test độc lập")
    st.caption(
        f"Ngưỡng đã khóa {r['threshold']:.4f} • không đổi theo thanh trượt. Không dùng test để chọn lại mô hình."
    )
    st.dataframe(pd.DataFrame([r["test"]]), hide_index=True)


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
    st.caption("Dữ liệu mới chưa có nhãn. Điểm rủi ro chưa được hiệu chuẩn.")
    key = b["key"]
    preview = b["val"][[key] + list(b["train"])].iloc[:120].copy()
    export(preview, "Tải tệp ví dụ từ validation")
    f = st.file_uploader("Chọn tệp mới · CSV hoặc Excel", type=["csv", "xlsx"])
    d = read(f) if f else preview
    if not f:
        st.info("Đang minh họa với 120 dòng validation đã ẩn nhãn.")
    if key not in d or d[key].isna().any() or d[key].duplicated().any():
        raise ValueError("Cần cột mã duy nhất " + key)
    if S.active == "Kaggle E-Commerce":
        d = ec.prepare(d)
    x = cg.align(b, d)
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


@st.cache_resource(show_spinner="Đang chuẩn bị mô hình thương mại điện tử…")
def commerce_model():
    path = cg.ROOT / "reports/ecommerce.joblib"
    return joblib.load(path) if path.exists() else ec.train()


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
        f"Thử nghiệm giữ tất cả khách và chia theo {audit['profiles']} nhóm thuộc tính đầu vào sau chuẩn hóa. Hai người khác nhau có thể có cùng hành vi. Kết quả chỉ mang tính tham khảo."
    )
    st.caption("Kết quả thử nghiệm đã lưu • " + summary["winner"] + " • test")
    st.dataframe(pd.DataFrame([summary["test"]]), hide_index=True)
    if st.button("Nạp dữ liệu Kaggle và kích hoạt mô hình", type="primary"):
        try:
            raw = ec.load()
            model = commerce_model()
        except Exception as e:
            st.error(
                "Không nạp được bản Kaggle. Có thể tải Excel thủ công theo README. "
                + str(e)
            )
            return
        S.bundle = model
        S.active = "Kaggle E-Commerce"
        S.source = (ec.prepare(raw), "Churn", "CustomerID", 1, S.active)
        S.features = model["report"]["features"].copy()
        S.pop("studio", None)
        S.history.append(
            dict(
                data=S.active,
                version=model["version"],
                winner=model["report"]["winner"],
                AP=model["report"]["validation"]["AP"],
            )
        )
        st.rerun()
    if S.active != "Kaggle E-Commerce":
        st.caption(
            "Nạp mô hình để xem phân nhóm và danh sách chăm sóc. Thao tác này sẽ thay mô hình đang dùng trong phiên."
        )
        return
    st.success("Đang dùng mô hình Kaggle trên toàn bộ dashboard.")
    raw = ec.load()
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
    if st.button("Quay lại IBM Telco"):
        S.bundle = starter()
        S.active = "IBM Telco"
        S.source = (cg.sample(), "Churn", "customerID", "Yes", S.active)
        S.features = S.bundle["report"]["features"].copy()
        S.pop("studio", None)
        st.rerun()


if "bundle" not in S:
    S.bundle = starter()
    S.active = "IBM Telco"
    S.source = (cg.sample(), "Churn", "customerID", "Yes", "IBM Telco")
    S.features = S.bundle["report"]["features"].copy()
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
    "Chọn biến": studio,
    "Huấn luyện": training,
    "Đánh giá": evaluate,
    "Dự đoán": predict,
    "Khách hàng": customer,
    "Thương mại điện tử": commerce,
}
with st.sidebar:
    st.html(
        """<div style="display:flex;gap:11px;align-items:center;font-weight:750;letter-spacing:-.8px;font-size:23px;color:white;padding:0 0 13px 6px"><span style="font-family:Material Symbols Rounded;font-weight:400;color:#81ebcd;font-size:32px">shield</span>ChurnGuard</div>"""
    )
    page = st.radio("KHÔNG GIAN ML", list(pages))
    st.divider()
    st.caption("MÔ HÌNH ĐANG DÙNG")
    st.write(r["winner"])
    st.caption(S.active)
try:
    pages[page]()
except (ValueError, KeyError, TypeError, ImportError, OSError) as err:
    st.error("Không thể xử lý. " + str(err))

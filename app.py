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
import external
import portable
from validation import chronological, partition, policy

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
[data-testid="stSidebar"] [role="radiogroup"] >div:nth-child(11) label:before{content:'compare_arrows'}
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
    return cg.demo(fast=True)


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
            "Mục tiêu % là tỷ lệ số ca rời bỏ thực tế muốn phát hiện trong nhóm. Số khách tối thiểu được tính trên dữ liệu lịch sử. Xem độ tin cậy của xác suất tại Kiểm định. Các mốc 40% và 70% trên biểu đồ tròn chỉ dùng để phân nhóm, độc lập với ngưỡng cảnh báo của mô hình."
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
    if {"PreferredLoginDevice", "PreferedOrderCat", "CashbackAmount"} <= set(d):
        d = ec.prepare(d)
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
        clean, _ = cg.validate(d, target, key, pos)
        S.source = (clean, target, key, pos, f.name if f else "IBM Telco")
        S.features = cg.schema(clean, target, key)
        S.cutoff = None
        S.pop("studio", None)
        st.success(
            "Đã chuẩn bị dữ liệu. Mở Chọn biến để xác nhận. Mô hình hiện tại được giữ đến khi huấn luyện xong."
        )


def studio():
    st.title("Chọn biến")
    d, target, key, pos, label = S.source
    st.caption(
        label + " · Khóa danh sách biến trước khi tính thống kê trên tập huấn luyện."
    )
    choices = cg.schema(d, target, key)
    st.write("Cột được loại theo tên, mã hoặc nhãn", [c for c in d if c not in choices])
    date = st.selectbox(
        "Ngày chốt từng hồ sơ · để trống khi dữ liệu không có mốc thời gian",
        [None] + [col for col in d if col not in (target, key)],
        index=0,
        format_func=lambda q: q or "Chia theo nhóm",
    )
    horizon = st.number_input(
        "Cửa sổ xác định rời bỏ (ngày)", 1, 3650, 30, disabled=date is None
    )
    features = st.multiselect(
        "Biến đưa vào mô hình",
        [c for c in choices if c != date],
        default=[c for c in S.features if c != date],
        key="studio",
    )
    if st.button("Lưu lựa chọn", disabled=not features):
        S.features = features
        S.cutoff = (date, horizon)
        st.success("Đã lưu. Mở Huấn luyện để chạy.")
    if (
        S.features
        and features == S.features
        and (date, horizon) == (S.get("cutoff") or (None, 30))
    ):
        _, yy = cg.validate(d, target, key, pos)
        args = d[features], yy, d[key]
        tr, ca, va, te, _, q = (
            chronological(
                *args, d[date], horizon, metadata=d.drop(columns=[target, key])
            )
            if date
            else partition(*args, metadata=d.drop(columns=[target, key]))
        )
        st.write(
            f"{q['groups']:,} nhóm · {q['duplicates']} hồ sơ trùng · {q['pairs']} cặp biến đổi · {q['near']} liên kết gần trùng · {q['overlap']} nhóm giao nhau"
        )
        dt = d.loc[tr, features]
        st.dataframe(
            pd.DataFrame(
                {
                    "Nhận xét": pd.Series(cg.advice(dt, target, key)),
                    "Thiếu": dt.isna().sum(),
                    "Giá trị riêng": dt.nunique(),
                }
            )
        )
        st.caption(
            "Thống kê chỉ dùng train của lựa chọn hiện tại. Thay đổi biến có thể đổi cách chia. Khóa thiết kế trước kiểm định cuối."
        )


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
        "Khoảng 60% học · 10% hiệu chỉnh · 10% chọn ngưỡng · 20% kiểm tra. Tối đa 17 cấu hình. Chọn theo AP trung bình 5 lượt trên train."
    )
    date, horizon = S.get("cutoff") or (None, 30)
    st.caption(
        f"Chia theo {date} · chờ {horizon} ngày"
        if date
        else "Chia theo nhóm hồ sơ · chưa kiểm định theo thời gian"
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
            date_col=date,
            horizon=horizon,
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
    st.subheader("Test giữ riêng trong lượt huấn luyện")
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
    st.caption(
        "Chấm điểm theo phiên bản đang dùng. Mở Kiểm tra ngoài để đối chiếu nhãn hoặc xử lý thiếu cột."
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
    if S.active == "Kaggle E-Commerce":
        d = ec.prepare(d)
    x = cg.align(b, d)
    empty = x.columns[x.isna().all()].tolist()
    if f and empty:
        st.warning(
            "Cột trống toàn bộ · "
            + ", ".join(empty)
            + ". Dùng Kiểm tra ngoài để thẩm định. Điểm ở đây dựa trên giá trị điền từ train."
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


@st.cache_resource(show_spinner="Đang chuẩn bị mô hình thương mại điện tử…")
def commerce_model():
    return ec.train(fast=True)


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
        S.cutoff = None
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
        S.cutoff = None
        S.pop("studio", None)
        st.rerun()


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
            k + " · test",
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
        "Logistic Regression học log-odds tuyến tính. Random Forest lấy trung bình các cây. Gradient Boosting và XGBoost thêm cây tuần tự để giảm sai số. AP đánh giá thứ hạng khi lớp rời bỏ hiếm."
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


@st.cache_resource(show_spinner="Đang học lại trên 11 biến từ dữ liệu gốc…")
def reduced_model():
    return portable.train(fast=True)


@st.cache_data(show_spinner="Đang kiểm tra bản Kaggle…")
def outside_sample():
    return external.example()


def transfer_page():
    st.title("Kiểm tra ngoài")
    commerce = S.active == "Kaggle E-Commerce"
    st.caption(
        "Chấm toàn bộ tệp bằng mô hình đã khóa. Cột nhãn chỉ dùng để đối chiếu sau dự báo."
    )
    model = b
    source = None
    if commerce:
        with st.expander("Độ ổn định khi chuyển bộ · 5 lần chia"):
            st.caption(
                "Kết quả đã lưu của hai cấu hình mẫu cố định trên cùng bộ giả lập. Hiệu chỉnh và chọn ngưỡng lại bằng dữ liệu gốc ở mỗi lần. Không chọn seed theo kết quả ngoài."
            )
            tests = []
            for file, kind in [
                ("transfer", "15 biến · điền thiếu"),
                ("transfer11", "11 biến chung"),
            ]:
                for run in json.loads(
                    (cg.ROOT / ("reports/" + file + ".json")).read_text()
                )["runs"]:
                    tests.append(
                        {
                            "Mẫu": kind,
                            "Seed": run["seed"],
                            "F1 nội bộ": run["internal"]["F1"],
                            "F1 ngoài": run["external"]["F1"],
                            "AP ngoài": run["external"]["AP"],
                        }
                    )
            st.dataframe(pd.DataFrame(tests), hide_index=True)
        if st.toggle("Thử mô hình 11 biến chung · học trên bộ gốc"):
            model = reduced_model()
        if st.toggle("Dùng bộ Kaggle giả lập của Suraj Bhandari"):
            try:
                source = outside_sample()
            except (OSError, ValueError) as err:
                st.warning(
                    "Chưa tải được tệp mẫu. Có thể tải CSV lên thủ công. " + str(err)
                )
    else:
        st.info(
            "Mở Thương mại điện tử và kích hoạt mô hình Kaggle để thử bộ 5.434 khách."
        )
    if source is None:
        upload = st.file_uploader(
            "Dữ liệu ngoài · CSV hoặc Excel",
            type=["csv", "xlsx"],
            key="outside" + model["version"],
        )
        if not upload:
            st.write(
                "Cần mã",
                model["key"],
                "· Nhãn tùy chọn",
                model["target"],
                "· Lớp dương",
                model["pos"],
            )
            st.write(list(model["train"]))
            return
        source = read(upload)
    d, missing, removed = external.prepare(model, source, commerce)
    ref = model["train"]
    st.caption(
        f"{model['report']['winner']} · {model['version']} · {len(d):,} dòng được giữ · loại {removed:,} dòng thiếu mã hoặc có mã lặp"
    )
    st.write("Đối chiếu biến sau chuẩn hóa")
    if commerce:
        st.caption(
            "Chuẩn hóa tên giờ dùng ứng dụng và số thiết bị. Quy đổi Desktop sang Computer, Mobile sang Mobile Phone. Kiểm tra cùng định nghĩa trước khi sử dụng."
        )
    st.dataframe(
        pd.DataFrame(
            [
                dict(
                    feature=c,
                    missing=float(d[c].isna().mean()),
                    status="Thiếu toàn bộ" if c in missing else "Có dữ liệu",
                )
                for c in ref
            ]
        ),
        hide_index=True,
        height=190,
    )
    if missing:
        st.warning(
            "Thiếu toàn bộ "
            + ", ".join(missing)
            + ". Dùng giá trị điền từ train có thể gây sai lệch lớn."
        )
        if not st.checkbox(
            "Tiếp tục thử nghiệm với giá trị điền từ train",
            key="allow" + model["version"],
        ):
            return
    x = cg.align(model, d)
    shifts = cg.drift(model, x)
    overlap = int(d[model["key"]].astype(str).isin(model["ids"]).sum())
    if overlap:
        st.warning(
            f"{overlap} mã cũng xuất hiện ở nguồn gốc. Kiểm tra định danh trước khi coi đây là kiểm định ngoài."
        )
    if shifts["Độ lệch TV"].max() >= 0.25:
        st.warning(
            "Có biến dịch chuyển mạnh (TV ≥ 0,25, mốc cảnh báo minh họa). Cần xác nhận đơn vị, kỳ quan sát và định nghĩa nhãn."
        )
    risk = model["model"].predict_proba(x)[:, 1]
    cut = model["report"]["threshold"]
    out = d[[model["key"]]].copy()
    out["score"] = risk
    out["alert"] = risk >= cut
    st.subheader(f"{int(out.alert.sum()):,} cảnh báo · ngưỡng {cut:.5f}")
    target = model["target"]
    if target in d:
        metrics = external.evaluate(model, d)
        out["y"] = external.labels(d[target], model["pos"])
        for col, k in zip(st.columns(4), ["Precision", "Recall", "F1", "AP"]):
            col.metric(k, f"{metrics[k]:.2%}")
        st.dataframe(pd.DataFrame([metrics]), hide_index=True)
    else:
        st.info("Tệp không có nhãn " + target + ". Chỉ hiển thị điểm và phân phối.")
    export(out.sort_values("score", ascending=False), "Tải toàn bộ dự đoán")
    code = st.selectbox(
        "Giải thích điểm theo mã",
        out.sort_values("score", ascending=False)[model["key"]].tolist(),
    )
    if st.button("Xem đóng góp SHAP"):
        factors = cg.local(model, x.loc[out[model["key"]] == code])
        st.caption(
            "Đóng góp trước hiệu chỉnh. Số dương tăng điểm, số âm giảm điểm. Đơn vị "
            + (
                "xác suất"
                if model["report"]["winner"] == "Random Forest"
                else "log-odds"
            )
        )
        st.dataframe(factors.rename("SHAP"))
    st.subheader("Độ lệch so với train")
    st.dataframe(shifts, hide_index=True)


if S.get("bundle", {}).get("report", {}).get("protocol") != 3:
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
    "Kiểm định": audit_page,
    "Ngân sách": budget_page,
    "Kiểm tra ngoài": transfer_page,
}
with st.sidebar:
    st.html(
        """<div style="display:flex;gap:11px;align-items:center;font-weight:750;letter-spacing:-.8px;font-size:23px;color:white;padding:0 0 13px 6px"><span style="font-family:Material Symbols Rounded;font-weight:400;color:#81ebcd;font-size:32px">shield</span>ChurnGuard</div>"""
    )
    page = st.radio("KHÔNG GIAN ML", list(pages))
    st.divider()
    st.caption("MÔ HÌNH ĐANG DÙNG")
    st.write(r["winner"])
    st.caption(S.active + " · v3 · " + b["version"])
try:
    pages[page]()
except (ValueError, KeyError, TypeError, ImportError, OSError) as err:
    st.error("Không thể xử lý. " + str(err))

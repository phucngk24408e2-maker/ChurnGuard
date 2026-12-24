"""ChurnGuard • One snapshot per customer. All transformations are fitted inside CV."""

import hashlib
import json
import re
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from validation import RiskModel, chronological, odds, partition, reliability

ROOT = Path(__file__).parent
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
SHA = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
SEED = 42
NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost"]


def sample():
    path = ROOT / "data/telco.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        payload = urllib.request.urlopen(URL, timeout=40).read()
        if hashlib.sha256(payload).hexdigest() != SHA:
            raise ValueError("Dữ liệu mẫu đã thay đổi")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Sai mã kiểm tra dữ liệu IBM")
    return clean(pd.read_csv(path))


def clean(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Tên cột bị trùng")
    for c in df:
        if not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype("str").str.strip().replace("", np.nan)
            df[c] = s
            if not re.search("id$|phone|code|zip", c, re.IGNORECASE):
                x = pd.to_numeric(s, errors="coerce")
                if x.count() == s.count():
                    df[c] = x
    return df.replace([np.inf, -np.inf], np.nan)


def advice(d, target, key):
    result = {}
    for c in d:
        n = re.sub("[^a-z0-9]", "", c.lower())
        if c in [target, key]:
            reason = "Khóa hoặc nhãn"
        elif re.search(
            "churn|attrition|exitdate|cancel|termination|closedate|reason|future|outcome|label|target|status|prediction|probability|churnscore|retention",
            n,
        ):
            reason = "Nguy cơ lộ nhãn"
        elif re.search(
            "id$|email|address|name$|phone(number)?$|date$|timestamp|maritalstatus|gender|seniorcitizen|^age$",
            n,
        ):
            reason = "Định danh, thời gian hoặc thuộc tính nhạy cảm"
        elif d[c].nunique() < 2 or d[c].isna().mean() > 0.8:
            reason = "Ít thông tin"
        elif not pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 100:
            reason = "Quá nhiều nhóm"
        else:
            reason = "Đề xuất"
        result[c] = reason
    return result


def validate(d, target, key, pos):
    d = d.drop_duplicates().reset_index(drop=True)
    if key == target or d[key].isna().any() or d[key].duplicated().any():
        raise ValueError("Chọn mã riêng cho từng khách. Cần một dòng mỗi khách.")
    if (
        d[target].isna().any()
        or d[target].nunique() != 2
        or pos not in d[target].values
        or d[target].value_counts().min() < 15
    ):
        raise ValueError("Cần nhãn nhị phân đầy đủ và ít nhất 15 bản ghi mỗi lớp.")
    y = (d[target] == pos).astype(int)
    return d, y


def split(d, target, key, pos):
    d, y = validate(d, target, key, pos)
    cols = schema(d, target, key)
    tr, ca, va, te, _, _ = partition(d[cols], y, d[key])
    return d, y, tr, ca, va, te


def schema(d, target, key):
    # Only column names, no preliminary data-dependent feature selection.
    return [
        c
        for c, msg in advice(d.iloc[:0], target, key).items()
        if msg in ("Đề xuất", "Ít thông tin")
    ]


def as_objects(x):
    return x.astype(object).where(x.notna(), np.nan)


def build(x):
    nums = x.select_dtypes(include="number").columns.tolist()
    cats = [c for c in x if c not in nums]
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        (
                            "fill",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                nums,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("object", FunctionTransformer(as_objects)),
                        (
                            "fill",
                            SimpleImputer(
                                strategy="most_frequent", keep_empty_features=True
                            ),
                        ),
                        (
                            "encode",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                max_categories=32,
                            ),
                        ),
                    ]
                ),
                cats,
            ),
        ]
    )
    return pre


def scores(y, p, t, k):
    y = np.asarray(y)
    p = np.asarray(p)
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= t, labels=[0, 1]).ravel())
    k = min(len(y), max(1, int(k)))
    hits = int(y[np.argsort(-p, kind="stable")[:k]].sum())
    return dict(
        AP=float(average_precision_score(y, p)),
        AUC=float(roc_auc_score(y, p)),
        Precision=tp / max(1, tp + fp),
        Recall=tp / max(1, tp + fn),
        F1=2 * tp / max(1, 2 * tp + fp + fn),
        Accuracy=(tp + tn) / len(y),
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
        K=k,
        Hits=hits,
        P_K=hits / k,
        R_K=hits / max(1, int(y.sum())),
        Lift=float(hits / k / y.mean()),
    )


def threshold(y, p, beta=1):
    a, b, t = precision_recall_curve(y, p)
    return float(t[np.argmax(((1 + beta**2) * a * b / (beta**2 * a + b + 1e-12))[:-1])])


def grouped(y, x):
    tr, cal, va, te, folds, _ = partition(x, y, np.arange(len(x)))
    return tr, cal, va, te, folds


def fit(
    df,
    target,
    key,
    pos,
    features,
    names=NAMES,
    beta=1,
    progress=None,
    preset=None,
    seed=42,
    date_col=None,
    horizon=30,
):
    d, y = validate(df, target, key, pos)
    if (
        not features
        or not names
        or not set(names) <= set(NAMES)
        or not set(features) <= set(schema(d, target, key))
    ):
        raise ValueError("Kiểm tra lại biến đầu vào và thuật toán")
    x = d[features]
    if date_col in features or date_col in (target, key):
        raise ValueError("Tách ngày chốt khỏi biến, mã và nhãn")
    tr, ca, va, te, folds, info = (
        chronological(
            x, y, d[key], d[date_col], horizon, metadata=d.drop(columns=[key, target])
        )
        if date_col
        else partition(x, y, d[key], seed, metadata=d.drop(columns=[key, target]))
    )
    allowed = advice(d.loc[tr], target, key)
    for col in features:
        if allowed[col] != "Đề xuất":
            raise ValueError("Xem lại biến trên train · " + col)
        v = x.loc[tr, col]
        if (
            v.nunique() == 2
            and v.notna().all()
            and y.loc[tr].groupby(v).nunique().max() == 1
        ):
            raise ValueError("Biến trùng hoặc đảo nhãn trên train · " + col)
    candidates = [
        (LogisticRegression(max_iter=500), {"alpha": [10.0, 1.0, 0.1]}),
        (
            RandomForestClassifier(n_estimators=90, n_jobs=2, random_state=SEED),
            {"min_samples_leaf": [1, 4, 12], "max_features": ["sqrt", 0.7]},
        ),
        (
            GradientBoostingClassifier(n_estimators=70, random_state=SEED),
            {"max_depth": [2, 3], "learning_rate": [0.05, 0.1]},
        ),
        (
            XGBClassifier(
                n_estimators=90, learning_rate=0.07, n_jobs=2, random_state=SEED
            ),
            {"max_depth": [2, 4], "min_child_weight": [1, 5]},
        ),
    ]
    rows = []
    configs = []
    coefficients = []
    best = -1
    for name, (est, grid) in zip(NAMES, candidates):
        if name not in names:
            continue
        pipe = Pipeline([("prep", build(x.loc[tr])), ("model", est)])
        if preset is not None:
            if name != preset["winner"]:
                continue
            model = pipe.set_params(**preset["leaderboard"][0]["Params"]).fit(
                x.loc[tr], y.loc[tr]
            )
            rows = preset["leaderboard"]
            configs = preset["grid"]
            coefficients = preset["logistic"]
            winner = name
            break
        if progress:
            progress(name)
        search = GridSearchCV(
            pipe,
            {"model__" + k: v for k, v in grid.items()},
            cv=folds,
            scoring="average_precision",
            error_score="raise",
        )
        search.fit(x.loc[tr], y.loc[tr])
        results = search.cv_results_
        for j, params in enumerate(results["params"]):
            configs.append(
                dict(
                    Model=name,
                    CV_AP=float(results["mean_test_score"][j]),
                    SD=float(results["std_test_score"][j]),
                    Params=params,
                )
            )
        row = configs[len(configs) - len(results["params"]) + search.best_index_]
        rows.append(row)
        if name == NAMES[0]:
            coefficients = odds(search.best_estimator_)
        if row["CV_AP"] > best:
            model = search.best_estimator_
            best = row["CV_AP"]
            winner = name
    model = RiskModel(model, x.loc[ca], y.loc[ca])
    pv = model.predict_proba(x.loc[va])[:, 1]
    t = threshold(y.loc[va], pv, beta)
    pt = model.predict_proba(x.loc[te])[:, 1]
    report = dict(
        winner=winner,
        protocol=3,
        seed=seed,
        group_profiles=True,
        quality=info,
        grid=configs,
        logistic=coefficients,
        calibrated=model.link is not None,
        calibration=dict(
            raw=reliability(y.loc[te], model.raw(x.loc[te])),
            final=reliability(y.loc[te], pt),
        ),
        threshold=t,
        beta=beta,
        sizes=[len(tr), len(ca), len(va), len(te)],
        leaderboard=sorted(rows, key=lambda r: -r["CV_AP"]),
        validation=scores(y.loc[va], pv, t, 100),
        test=scores(y.loc[te], pt, t, 100),
        features=features,
    )
    ver = hashlib.sha256(
        pd.util.hash_pandas_object(d, index=False).values.tobytes()
        + json.dumps(report).encode()
    ).hexdigest()[:10]
    return dict(
        report=report,
        version=ver,
        model=model,
        key=key,
        target=target,
        pos=str(pos),
        train=x.loc[tr],
        val=d.loc[va],
        y=y.loc[va].to_numpy(),
        p=pv,
        ids=set(d[key].astype(str)),
    )


def align(bundle, d):
    ref = bundle["train"]
    missing = ref.columns.difference(d.columns)
    if len(missing):
        raise ValueError("Thiếu cột " + ", ".join(missing))
    x = d[ref.columns].copy()
    for c in x:
        if pd.api.types.is_numeric_dtype(ref[c]):
            x[c] = pd.to_numeric(x[c], errors="raise")
        else:
            x[c] = x[c].astype("str")
    return x


def local(bundle, x):
    import shap

    pre, est = bundle["model"].base.steps
    prep = pre[1]
    model = est[1]
    z = prep.transform(x)
    bg = prep.transform(
        bundle["train"].sample(min(80, len(bundle["train"])), random_state=42)
    )
    if isinstance(model, LogisticRegression):
        values = shap.LinearExplainer(model, bg)(z).values
    else:
        values = shap.TreeExplainer(model)(z).values
    if values.ndim == 3:
        values = values[:, :, 1]
    names = list(prep.transformers_[0][2])
    cats = prep.transformers_[1][2]
    if cats:
        enc = prep.named_transformers_["cat"]["encode"]
        for c, cat in zip(cats, enc.categories_):
            names.extend([c] * min(32, len(cat)))
    return (
        pd.Series(values[0], index=names)
        .groupby(level=0)
        .sum()
        .sort_values(key=abs, ascending=False)
    )


def drift(bundle, x):
    rows = []
    for c, s in bundle["train"].items():
        a, b = s, x[c]
        if pd.api.types.is_numeric_dtype(s):
            edges = np.unique(
                np.r_[-np.inf, s.quantile(np.arange(0.1, 1, 0.1)).values, np.inf]
            )
            a, b = pd.cut(a, edges), pd.cut(b, edges)

        def dist(col):
            return col.astype("str").fillna("∅").value_counts(normalize=True)

        rows.append((c, float(dist(a).sub(dist(b), fill_value=0).abs().sum() / 2)))
    return pd.DataFrame(rows, columns=["Biến", "Độ lệch TV"]).sort_values(
        "Độ lệch TV", ascending=False
    )


def demo(fast=False):
    d = sample()
    f = [
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
    ]
    preset = json.loads((ROOT / "reports/metrics.json").read_text()) if fast else None
    return fit(d, "Churn", "customerID", "Yes", f, progress=print, preset=preset)


if __name__ == "__main__":
    from core import demo as train_demo

    b = train_demo()
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(b["report"], indent=2))
    joblib.dump(b, out / "demo.joblib", compress=3)
    print(b["report"])


def cohorts(bundle):
    labels, points = bundle["y"], bundle["p"]
    ordered = np.argsort(-points, kind="stable")
    subsets = [("Tất cả khách hàng", ordered)]
    val = bundle["val"]
    aliases = {
        "Month-to-month": "Hợp đồng tháng",
        "One year": "Hợp đồng 1 năm",
        "Two year": "Hợp đồng 2 năm",
    }
    for field in ("Contract", "Complain", "CityTier", "InternetService"):
        if field not in bundle["train"]:
            continue
        col = val[field]
        if col.nunique() > 8:
            continue
        for v in col.dropna().unique():
            name = aliases.get(str(v), field + " · " + str(v))
            if field == "Complain":
                name = {"0": "Không khiếu nại", "1": "Có khiếu nại"}.get(str(v), name)
            if field == "CityTier":
                name = "Khu vực cấp " + str(v)
            if field == "InternetService":
                name = "Internet · " + str(v)
            subsets.append(
                (name, ordered[col.eq(v).fillna(False).to_numpy(dtype=bool)[ordered]])
            )
    groups = []
    for name, idx in subsets:
        counts = np.histogram(points[idx], bins=[0, 0.4, 0.7, 1])[0]
        groups.append(
            dict(
                name=name,
                sum=np.r_[0, labels[idx].cumsum()].tolist(),
                bins=counts[::-1].tolist(),
            )
        )
    return subsets, groups

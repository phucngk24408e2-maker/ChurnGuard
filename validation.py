"""Grouping, calibration and policy diagnostics for snapshot classification."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import DisjointSet
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold


def identify(x, ids, metadata=None):
    # High precision heuristics only. Never merge on label.
    n = len(x)
    g = DisjointSet(range(n))
    exact = pd.util.hash_pandas_object(x, index=False).to_numpy()

    def connect(sig):
        seen = {}
        for i, h in enumerate(sig):
            if h in seen:
                g.merge(i, seen[h])
            else:
                seen[h] = i

    connect(exact)
    pairs = 0
    fields = [
        "NumberOfDeviceRegistered",
        "CashbackAmount",
        "SatisfactionScore",
        "CityTier",
        "Complain",
    ]
    source = metadata if metadata is not None else x
    if set(fields) <= set(source):
        lookup = {
            v: i
            for i, v in enumerate(pd.to_numeric(ids, errors="coerce"))
            if pd.notna(v)
        }
        values = source[fields].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        for key, i in lookup.items():
            j = lookup.get(key + 2815)
            if j is not None and np.allclose(
                values[j] - values[i], [1, 25, 0, 0, 0], rtol=0, atol=1e-6
            ):
                g.merge(i, j)
                pairs += 1
    # Detect small edits to numeric values when all remaining attributes match.
    near = 0
    if x.shape[1] >= 6:
        nums = x.select_dtypes("number")
        hashes = [pd.util.hash_pandas_object(x[c], index=False).to_numpy() for c in x]
        signature = np.bitwise_xor.reduce(
            [
                np.left_shift(v, i % 31) | np.right_shift(v, 64 - i % 31)
                for i, v in enumerate(hashes)
            ]
        )
        for i, c in enumerate(x):
            if c not in nums:
                continue
            v = hashes[i]
            sig = signature ^ (
                np.left_shift(v, i % 31) | np.right_shift(v, 64 - i % 31)
            )
            data = nums[c].to_numpy(float)
            order = np.lexsort((data, sig))
            left, right = order[:-1], order[1:]
            with np.errstate(invalid="ignore"):
                delta = np.abs(data[left] - data[right])
                same = (
                    (sig[left] == sig[right])
                    & (delta > 0)
                    & (
                        delta
                        <= 0.001
                        * np.maximum(1, np.minimum(abs(data[left]), abs(data[right])))
                    )
                )
            for a, b in zip(left[same], right[same]):
                if x.iloc[int(a)].drop(c).equals(x.iloc[int(b)].drop(c)) and g.merge(
                    int(a), int(b)
                ):
                    near += 1
    groups = np.array([g[i] for i in range(n)])
    return groups, dict(
        groups=g.n_subsets,
        duplicates=n - len(set(exact)),
        pairs=pairs,
        near=near,
        largest=max(map(len, g.subsets())),
    )


def partition(x, y, ids, seed=42, metadata=None):
    groups, info = identify(x, ids, metadata)

    def cuts(ix, k):
        if len(set(groups[ix])) < k:
            raise ValueError(
                "Quá ít nhóm độc lập. Kiểm tra dữ liệu và các biến đã chọn."
            )
        for a, b in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(
            ix, y.iloc[ix], groups[ix]
        ):
            if min(y.iloc[ix[a]].nunique(), y.iloc[ix[b]].nunique()) < 2:
                raise ValueError(
                    "Mỗi phần cần có cả hai nhãn. Hãy bổ sung nhóm độc lập."
                )
            if set(groups[ix[a]]) & set(groups[ix[b]]):
                raise ValueError("Nhóm bị giao nhau")
            yield a, b

    rest, test = next(cuts(np.arange(len(x)), 5))
    a, b = next(cuts(rest, 4))
    train = rest[a]
    u, v = next(cuts(rest[b], 2))
    cal, val = rest[b][u], rest[b][v]
    folds = list(cuts(train, 5))
    info["fold_positives"] = [int(y.iloc[train[j]].sum()) for _, j in folds]
    info["overlap"] = sum(
        len(set(groups[q]) & set(groups[w]))
        for q, w in [
            (train, cal),
            (train, val),
            (train, test),
            (cal, val),
            (cal, test),
            (val, test),
        ]
    )
    return train, cal, val, test, folds, info


class RiskModel:
    def __init__(self, base, x, y):
        self.base = base
        p = self.raw(x)
        self.link = None
        if min(np.bincount(y)) >= 10:
            link = LogisticRegression(alpha=0.01, max_iter=500).fit(p[:, None], y)
            if link.coef_[0, 0] > 0:
                self.link = link

    def raw(self, x):
        return self.base.predict_proba(x)[:, 1]

    def predict_proba(self, x):
        p = self.raw(x)
        return (
            self.link.predict_proba(p[:, None])
            if self.link is not None
            else np.column_stack([1 - p, p])
        )


def reliability(y, p):
    y = np.asarray(y)
    bins = np.minimum((p * 10).astype(int), 9)
    points = []
    for j in np.unique(bins):
        keep = bins == j
        points.append(
            dict(
                n=int(keep.sum()),
                score=float(p[keep].mean()),
                rate=float(y[keep].mean()),
            )
        )
    return dict(
        Brier=float(brier_score_loss(y, p)),
        ECE=sum(q["n"] * abs(q["score"] - q["rate"]) for q in points) / len(p),
        bins=points,
    )


def policy(y, p, loss, cost, budget, success):
    if min(cost, loss, budget) < 0 or not 0 <= success <= 1:
        raise ValueError("Thông số không hợp lệ")
    limit = len(p) if not cost else min(len(p), int(budget // cost))
    order = np.argsort(-p, kind="stable")
    ranked = p[order]
    hits = np.r_[0, np.cumsum(np.asarray(y)[order])]
    k = np.r_[0, np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True]) + 1]
    k = k[k <= limit]
    result = pd.DataFrame(
        dict(
            K=k,
            threshold=np.r_[np.inf, ranked][k],
            hits=hits[k],
            spend=k * cost,
            net=hits[k] * loss * success - k * cost,
        )
    )
    return result, result.iloc[int(result.net.argmax())]


def odds(pipeline):
    prep = pipeline["prep"]
    names = list(prep.transformers_[0][2])
    if not names:
        return []
    scale = prep.named_transformers_["num"]["scale"].scale_
    return [
        dict(
            feature=n,
            beta=float(v),
            sd=float(s),
            per_unit=float(v / s),
            OR=float(np.exp(v / s)) if abs(v / s) < 700 else None,
        )
        for n, v, s in zip(names, pipeline["model"].coef_[0], scale)
    ]


def chronological(x, y, ids, dates, horizon, metadata=None):
    """Use forward windows. Drop earlier observations with immature labels or shared groups."""
    from sklearn.model_selection import TimeSeriesSplit

    if horizon < 1:
        raise ValueError("Cần khai báo số ngày theo dõi")
    ts = pd.to_datetime(dates.astype(str), errors="coerce", utc=True).dt.normalize()
    if ts.isna().any() or ts.nunique() < 12:
        raise ValueError("Cần tối thiểu 12 ngày chốt khác nhau, định dạng YYYY-MM-DD")
    groups, info = identify(x, ids, metadata)
    days = np.sort(ts.to_numpy(dtype="datetime64[D]"))
    values = ts.to_numpy(dtype="datetime64[D]")
    cuts = days[(np.array([0.6, 0.7, 0.8]) * len(days)).astype(int)]
    part = np.searchsorted(cuts, values, side="right")
    delay = np.timedelta64(horizon, "D")

    def check(ix):
        if y.iloc[ix].nunique() != 2:
            raise ValueError(
                "Mỗi khoảng thời gian cần hai nhãn sau khi loại nhóm giao nhau và chờ đủ thời gian quan sát."
            )
        return ix

    pieces = []
    for i in range(4):
        keep = part == i
        if i < 3:
            keep &= (values + delay < cuts[i]) & ~np.isin(groups, groups[part > i])
        pieces.append(check(np.flatnonzero(keep)))
    tr = pieces[0]
    dates_train = values[tr]
    unique = np.unique(dates_train)
    folds = []
    for a, b in TimeSeriesSplit(5).split(unique):
        v = np.flatnonzero(np.isin(dates_train, unique[b]))
        t = np.flatnonzero(
            (dates_train + delay < unique[b[0]]) & ~np.isin(groups[tr], groups[tr[v]])
        )
        check(tr[v])
        check(tr[t])
        folds.append((t, v))
    info.update(
        horizon=int(horizon),
        cuts=[str(d) for d in cuts],
        excluded=len(x) - sum(map(len, pieces)),
        overlap=sum(
            len(set(groups[ix]) & set(groups[jx]))
            for j, ix in enumerate(pieces)
            for jx in pieces[:j]
        ),
        fold_positives=[int(y.iloc[tr[j]].sum()) for _, j in folds],
    )
    return *pieces, folds, info


def intervals(y, p, t, groups, draws=1000):
    """Conditional percentile intervals. Resample whole groups of test rows."""
    y = np.asarray(y)
    _, g = np.unique(groups, return_inverse=True)
    count = g.max() + 1
    rng = np.random.default_rng(42)
    hit = p >= t
    counts = np.stack(
        [
            np.bincount(g, weights=mask, minlength=count)
            for mask in (hit & (y == 1), hit & (y == 0), ~hit & (y == 1))
        ],
        axis=1,
    )
    tp, fp, fn = counts[rng.integers(0, count, size=(draws, count))].sum(axis=1).T
    vals = {
        "Precision": tp / np.maximum(1, tp + fp),
        "Recall": tp / np.maximum(1, tp + fn),
        "F1": 2 * tp / np.maximum(1, 2 * tp + fp + fn),
    }
    return {name: np.quantile(v, [0.025, 0.975]).tolist() for name, v in vals.items()}

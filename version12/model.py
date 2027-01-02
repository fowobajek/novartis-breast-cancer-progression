import warnings

import numpy as np

import pandas as pd

from itertools import combinations

from pathlib import Path

from scipy.linalg import cho_factor, cho_solve, cholesky, solve, solve_triangular

from scipy.optimize import brentq, minimize

from scipy.sparse import csr_matrix

from scipy.spatial.distance import cdist

from scipy.special import expit, gammaincinv, log_ndtr, logsumexp, ndtri, softmax

from scipy.stats import qmc

from sklearn.model_selection import KFold

from threadpoolctl import threadpool_limits

from types import SimpleNamespace

ID = "USUBJID"

TARGET = ["PROGRESSDAY", "PROGRESS"]

def read(root, split):
    root = Path(root)
    raw = pd.read_csv(root / (split + ".csv"), dtype={ID: str}).set_index(ID)
    assert raw.index.is_unique and not raw.index.hasnans
    if split == "train":
        assert (raw.PROGRESSDAY > 99).all() and raw.PROGRESS.isin([0, 1]).all()
    base = raw.drop(columns=TARGET, errors="ignore")
    ids = base.index

    def table(name):
        d = pd.read_csv(root / split / (name + ".csv"), dtype={ID: str}).set_index(ID)
        assert d.index.isin(ids).all()
        d = d.apply(pd.to_numeric, errors="raise").astype(float)
        assert not (d.filter(regex="DAY$") > 99).any().any(), name
        return d

    assert (base.STAGEINITDAY.dropna() <= 99).all()
    f = {}

    def add(group, name, col):
        k = group + "__" + name
        assert k not in f
        f[k] = col.reindex(ids).astype(float)

    def count(group, name, cond):
        add(group, name, cond.astype(float).groupby(level=0).sum().reindex(ids, fill_value=0))

    def anyof(group, name, cond):
        add(group, name, cond.groupby(level=0).max().reindex(ids, fill_value=False))

    def years(s):
        return np.log1p(s.clip(lower=0) / 90)

    for c in (
        ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC"]
        + ["METALOC" + str(i) for i in range(1, 7)]
        + ["RECSTATUS" + str(i) for i in range(1, 4)]
        + ["THERAPY" + str(i) for i in range(1, 5)]
    ):
        add("base", c, base[c])
    grade = base.HISTGRAD.where(base.HISTGRAD.between(1, 4))
    add("base", "grade", grade)
    add("base", "sites", base.filter(regex="^METALOC").sum(axis=1, min_count=1))
    add("base", "iv", base.STAGEINIT.eq(8))
    add("base", "diagnosis", years(-base.STAGEINITDAY))
    for c in [
        "RECSTATUS1",
        "RECSTATUS2",
        "RECSTATUS3",
        "STAGEINIT",
        "STAGEBSL",
        "HISTGRAD",
        "MENOSTAT",
    ]:
        add("process", c, base[c].isna() | base[c].eq(99))
    for v in [1, 2, 3, 97, 98]:
        add("extra", "eth" + str(v), base.ETHNIC.eq(v))
    for c in ["CTCCOUNT", "SAECOUNT", "MHCOUNT", "CMCOUNT"]:
        add("safety", c, np.log1p(base[c]))
    for v in [1, 2]:
        add("safety", "action" + str(v), base.AEACNRIB.eq(v))
    for c in base.filter(regex="^(SAE|CTC|MH|CM).*_"):
        add("codes", c, np.log1p(base[c].fillna(0)))
    # Prior therapy history, including time since the most recent prior regimen.
    m, r, s = map(table, ["PriorMED", "PriorRAD", "PriorSUR"])
    for h, label, start, end in [
        (m, "med", "PTMEDSTARTDAY", "PTMEDENDDAY"),
        (r, "rad", "RADIOSTARTDAY", "RADIOENDDAY"),
        (s, "sur", "SURGERYDAY", "SURGERYDAY"),
    ]:
        size = h.groupby(level=0).size().reindex(ids, fill_value=0)
        add("hist", label + "n", np.log1p(size))
        add("hist", label + "any", size.gt(0))
        add("hist", label + "gap", years(-h[end].groupby(level=0).max()))
        add("detail", label + "first", years(-h[start].groupby(level=0).min()))
        if start != end:
            add("detail", label + "duration", years((h[end] - h[start]).groupby(level=0).max()))
    for col, n in [
        ("PTMEDNAM", 6),
        ("PTMEDSET", 3),
        ("PTMEDBRESP", 4),
        ("PTMEDREAS", 2),
        ("RADIOLOC", 6),
        ("RADIOSET", 3),
        ("SURGERYRESIDIS", 1),
    ]:
        d = next(x for x in (m, r, s) if col in x)
        for j in range(1, n + 1):
            anyof(
                (
                    "hist"
                    if col in ["PTMEDNAM", "PTMEDSET", "PTMEDREAS", "SURGERYRESIDIS"]
                    else "detail"
                ),
                col + str(j),
                d[col].eq(j),
            )
    count("hist", "progressions", m.PTMEDREAS.eq(1))
    end = m.PTMEDENDDAY
    for v in (1, 2, 3, 4, 5, 6):
        opt = m.PTMEDNAM.eq(v)
        add(
            "detail",
            "duration" + str(v),
            years((end - m.PTMEDSTARTDAY).where(opt).groupby(level=0).max()),
        )
        anyof("detail", "reason" + str(v), opt & m.PTMEDREAS.eq(1))
        anyof("detail", "recent" + str(v), opt & end.ge(-365))
    for j in [90, 365, 730, 1825]:
        anyof("detail", "med" + str(j), end.ge(-j))
        anyof("detail", "prog" + str(j), end.ge(-j) & m.PTMEDREAS.eq(1))
        add("extra", "dx" + str(j), base.STAGEINITDAY.ge(-j))
    # Aggregate repeat measures within day before estimating change.
    for name, day in [
        ("ECOG", "ECOGDAY"),
        ("VS", "VSTESTDAY"),
        ("QS1", "QSDAY"),
        ("QS2", "QSDAY"),
        ("ECG", "ECGDAY"),
    ]:
        d = table(name)
        for c, lo, hi in [
            ("WEIGHT", 25, 240),
            ("HEIGHT", 110, 220),
            ("HRTRATE", 30, 190),
            ("SYSBP", 60, 250),
            ("DIABP", 25, 160),
            ("QTCFTIME", 250, 650),
            ("EGHEARTRAT", 30, 190),
            ("QTINTERV", 200, 650),
            ("RRINTERV", 300, 2100),
        ]:
            if c in d:
                d[c] = d[c].where(d[c].between(lo, hi))
        if name == "VS":
            d["BMI"] = d.WEIGHT / (d.HEIGHT / 100) ** 2
            d["pulsepressure"] = d.SYSBP - d.DIABP
        if name.startswith("QS"):
            t = d.drop(columns=day).copy()
            for c in ["SCORE3", "SCORE4"]:
                if c in t:
                    t[c] = 100 - t[c]
            d[name + "total"] = t.mean(axis=1)
        d = d.reset_index().groupby([ID, day], as_index=False, sort=True).mean().set_index(ID)
        g = d[day].groupby(level=0)
        add("process", name + "visits", np.log1p(g.size().reindex(ids, fill_value=0)))
        add("process", name + "first", g.min())
        add("process", name + "last", g.max())
        for j in (0, 42, 70, 84, 91):
            anyof("process", name + str(j), d[day].le(0) if not j else d[day].ge(j))
        for c in d.columns.drop(day):
            a = d[c].dropna()
            b = d.loc[d[c].notna(), day]
            gp = a.groupby(level=0)
            first, last = gp.first(), gp.last()
            diff = (last - first).where(gp.size() >= 2)
            if c == "WEIGHT":
                diff = 100 * diff / first
                add("health", "weight_change", diff.clip(-12, 12))
                add("health", "weight_loss", (-diff).clip(0, 10))
            if c == "ECOG":
                add("health", "worst", gp.max())
                add("health", "change", diff)
                add("health", "latest", last)
            gr = {"ECOG": "health", "VS": "vital", "QS1": "qol", "QS2": "qol", "ECG": "ecg"}[name]
            if c in ["QRSINTERV", "PRINTERV"]:
                gr = "specific"
            add(gr, c + "mean", gp.mean())
            if c in ["HEIGHT", "QTINTERCAT", "QRSINTERV", "PRINTERV"]:
                continue
            add(gr if name.startswith("QS") else "trajectory", c + "last", last)
            add("trajectory", c + "first", first)
            add("trajectory", c + "diff", diff)
            add("trajectory", c + "std", gp.std())
            early = a.where(b <= 14).groupby(level=0).mean()
            late = a.where(b >= 45).groupby(level=0).mean()
            add("trajectory", c + "late", late)
            add("trajectory", c + "contrast", late - early)
    X = pd.DataFrame(f, index=ids).replace([np.inf, -np.inf], np.nan)
    add("health", "pulse", X["vital__HRTRATEmean"].fillna(X["ecg__EGHEARTRATmean"]))
    add("health", "bmi", X["vital__BMImean"])
    add("health", "physical", X["qol__SCORE2last"])
    add("health", "symptoms", X["qol__SCORE3last"])
    add("health", "global", X["qol__SCORE1last"])
    return raw, pd.DataFrame(f, index=ids).replace([np.inf, -np.inf], np.nan)

def enhance(x):
    # Recency and treatment context. Use the same transformations for all masked codes.
    a = {}
    days = 90 * np.expm1(x.base__diagnosis)
    gap = 90 * np.expm1(x.hist__medgap)
    dur = 90 * np.expm1(x.detail__medduration)
    h = x.hist__medany
    relapse = x.hist__PTMEDREAS1
    de = x.base__iv
    for n in (180, 730, 1825):
        a["course__recent" + str(n)] = np.exp(-gap / n).fillna(0)
        a["course__interval" + str(n)] = np.exp(-days / n) * h
        a["course__long" + str(n)] = (1 - np.exp(-dur / n)).fillna(0)
    a["course__prior_rate"] = x.hist__medn / (1 + days / 730)
    a["course__ivprior"] = de * h
    a["course__recent_progression"] = relapse * np.exp(-gap / 365).fillna(0)
    a["course__medearly"] = (gap <= 730) & (dur <= 730)
    a["course__untreated"] = (h == 0) & (days < 180)
    a["course__early"] = (days < 365) & (days >= 90)
    a["course__old"] = days > 1825
    a["course__shortgap"] = (gap < 180) & (days > 730)
    a["course__since"] = np.log1p((days - gap).clip(lower=0) / 90)
    a["course__ratiodur"] = dur / (days + 90)
    a["course__earlyrad"] = x.hist__radgap.lt(np.log(3))
    a["course__earlysur"] = x.hist__surgap.lt(np.log(3))
    a["course__medrecent"] = x.detail__med730
    for c in x.filter(regex="^base__(THERAPY[12]|METALOC|RECSTATUS|grade|AGEGROUP|sites)"):
        a["cross__" + c + "a"] = x[c] * h
        a["cross__" + c + "b"] = x[c] * de
        a["cross__" + c + "c"] = x[c] * relapse
    for c in ["base__AGEGROUP", "base__grade", "health__latest", "base__sites", "base__STAGEINIT"]:
        for v in range(1, 6):
            a["bins__" + c + str(v)] = x[c].eq(v)
    # Summaries that do not require a fixed study visit calendar.
    for c in ["SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5", "QS1total", "QS2total"]:
        a["status__" + c] = x["trajectory__" + c + "first"]
    for c in ["RRINTERV", "EGHEARTRAT", "HRTRATE", "pulsepressure", "ECOG", "WEIGHT", "SYSBP"]:
        a["status__" + c] = x["trajectory__" + c + "last"]
    a["status__pp"] = x.vital__pulsepressuremean
    a["status__rr"] = x.ecg__RRINTERVmean
    a["status__delta"] = x.trajectory__ECOGcontrast
    a["status__weight"] = x.trajectory__WEIGHTcontrast / x.vital__WEIGHTmean * 100
    a["status__laststatus"] = x.health__latest - x.trajectory__ECOGfirst
    return pd.concat([x, pd.DataFrame(a, index=x.index, dtype=float)], axis=1)

def extend(root, split, x):
    ids = x.index
    f = {}
    for table, day in [
        ("ECOG", "ECOGDAY"),
        ("VS", "VSTESTDAY"),
        ("QS1", "QSDAY"),
        ("ECG", "ECGDAY"),
    ]:
        d = pd.read_csv(Path(root) / split / (table + ".csv"), dtype={ID: str}).set_index(ID)
        t = (
            d[day]
            .dropna()
            .reset_index()
            .drop_duplicates()
            .sort_values([ID, day])
            .set_index(ID)[day]
        )
        g = t.groupby(level=0)
        diff = g.diff().groupby(level=0)
        u = "schedule__" + table
        f[u + "gap"] = diff.max()
        f[u + "late"] = diff.last()
        f[u + "spread"] = diff.std()
        f[u + "pre"] = t.where(t <= 0).groupby(level=0).max()
        f[u + "start"] = t.where(t > 0).groupby(level=0).min()
        f[u + "n"] = t.gt(45).groupby(level=0).sum().reindex(ids, fill_value=0)
        f[u + "post"] = t.gt(0).groupby(level=0).sum().reindex(ids, fill_value=0)
        f[u + "stopped"] = g.max().between(1, 63)
        f[u + "early"] = g.min().lt(-14)
        f[u + "routine"] = (t.clip(lower=0) % 28).groupby(level=0).median()
        if table != "VS":
            continue
        for c, low, high in [
            ("WEIGHT", 25, 240),
            ("HRTRATE", 30, 190),
            ("DIABP", 25, 160),
            ("SYSBP", 60, 250),
        ]:
            v = d[c].where(d[c].between(low, high))
            v = v.reset_index().assign(day=d[day].values).groupby([ID, "day"])[c].mean().dropna()
            t = pd.Series(v.index.get_level_values(1), index=v.index)
            gg = v.groupby(level=0)
            a = t - t.groupby(level=0).transform("mean")
            slope = (a * v).groupby(level=0).sum() / (a * a).groupby(level=0).sum().clip(lower=150)
            f["trend__" + c + "slope"] = slope
            f["trend__" + c + "range"] = gg.max() - gg.min()
            f["trend__" + c + "peak"] = gg.max()
            f["trend__" + c + "low"] = gg.min()
            f["trend__" + c + "recent"] = gg.last() - gg.mean()
            if c == "WEIGHT":
                base = gg.first()
                f["trend__rel"] = slope * 100 * 80 / base
                f["trend__relmin"] = (gg.min() / base - 1) * 100
                f["trend__relmax"] = (gg.max() / base - 1) * 100
                f["trend__rellast"] = (gg.last() / gg.max() - 1) * 100
                f["trend__losing"] = (gg.last() / base) < 0.97
    return pd.concat([x, pd.DataFrame(f, index=ids, dtype=float)], axis=1)

def blocks(x):
    def tag(c):
        k, v = c.split("__", 1)
        if k == "base":
            if v.startswith("METALOC"):
                return "sites"
            if v in ["grade", "AGEGROUP", "STAGEBSL"] or v.startswith("RECSTATUS"):
                return "primary"
            if v.startswith("THERAPY"):
                return "tx"
            return "other"
        if k == "codes":
            return "ae" if v.startswith(("CTC", "SAE")) else ("mh" if v.startswith("MH") else "cm")
        if k == "hist" and v.startswith("PTMEDNAM"):
            return "names"
        if k == "health" and v in ["worst", "latest", "change", "ECOGmean"]:
            return "ec"
        if k == "health" and v.startswith("weight"):
            return "wt"
        if k == "status" and v.startswith(("SCORE", "QS")):
            return "q0"
        return k

    return np.array([tag(k) for k in x.columns])

def intervals(root, split, x):
    m = pd.read_csv(Path(root) / split / "PriorMED.csv", dtype={ID: str}).set_index(ID)
    end = m.PTMEDENDDAY
    start = m.PTMEDSTARTDAY
    last = end.groupby(level=0).transform("max")
    recent = end.eq(last)
    dur = (end - start).clip(lower=0)
    f = {}
    for k, mask in [
        ("last", recent),
        ("failed", m.PTMEDREAS.eq(1)),
        ("other", m.PTMEDREAS.eq(2)),
        ("adj", m.PTMEDSET.eq(1)),
        ("neo", m.PTMEDSET.eq(2)),
    ]:
        for label, v in [("span", dur), ("ago", -end), ("start", -start)]:
            v = v.where(mask)
            s = v.groupby(level=0).max() if label == "span" else v.groupby(level=0).min()
            f["interval__" + k + label] = np.log1p(s.clip(lower=0) / 180)
        for lim in [180, 730, 1825]:
            a = (end >= -lim) & mask
            f["interval__" + k + str(lim)] = a.groupby(level=0).sum().reindex(x.index, fill_value=0)
    for k in [180, 730, 1825, 3650]:
        for typ, s in [("start", start), ("end", end)]:
            f["density__" + typ + str(k)] = (
                np.exp(s / k).groupby(level=0).sum().reindex(x.index, fill_value=0)
            )
        f["density__" + str(k)] = (
            ((end.clip(lower=-k) - start.clip(lower=-k)).clip(lower=0) / k)
            .groupby(level=0)
            .sum()
            .reindex(x.index, fill_value=0)
        )
    days = 90 * np.expm1(x.base__diagnosis)
    for label, v in [
        ("med", x.hist__medgap),
        ("sur", x.hist__surgap),
        ("rad", x.hist__radgap),
        ("diagnosis", x.base__diagnosis),
    ]:
        gap = 90 * np.expm1(v)
        for k in (60, 180, 365, 730, 1460, 2920):
            f["time__" + label + str(k)] = np.minimum(gap / k, 1).fillna(1)
        f["time__" + label + "delay"] = np.log1p((days - gap).clip(lower=0) / 365)
    return pd.concat([x, pd.DataFrame(f, index=x.index, dtype=float)], axis=1)

ROBUST = dict(
    sites=1.5,
    primary=1.5,
    tx=0.3,
    other=0.35,
    safety=0.42,
    ec=0.51,
    wt=0.31,
    health=0.2,
    hist=0.92,
    names=0.42,
    course=0.62,
    detail=0.18,
    q0=0.23,
    status=0.16,
    qol=0.1,
    vital=0.18,
    ecg=0.1,
    trajectory=0.055,
    trend=0.09,
    bins=0.1,
    cross=0.08,
    cm=0.1,
    mh=0.34,
    ae=0.12,
    process=0.2,
    extra=0.27,
    specific=0.14,
    schedule=0.06,
)

TRANSPORT = {
    k: v
    for k, v in ROBUST.items()
    if k
    not in ("process", "schedule", "specific", "extra", "cm", "mh", "ae", "trajectory", "trend")
}

def scale_fitted(x, z):
    # Floors on variance shrink sparse indicators. All cutoffs from training.
    x, z = x.to_numpy(float), z.to_numpy(float)
    ok = np.isfinite(x).sum(0) >= 12
    x, z = x[:, ok], z[:, ok]
    lo, hi = np.nanpercentile(x, [1, 99], axis=0)
    x, z = x.clip(lo, hi), z.clip(lo, hi)
    mean = np.nanmean(x, 0)
    x, z = np.nan_to_num(x - mean), np.nan_to_num(z - mean)
    sd = x.std(0).clip(0.34)
    return x / sd, z / sd, ok

def ridge(x, z, t, e, alpha, loss="cox"):
    order = np.argsort(-t)
    t, e, x = t[order], e[order], np.ascontiguousarray(x[order])
    # Breslow risk sets include all tied observations.
    ends = np.searchsorted(-t, -t, side="right") - 1
    if loss in ("early", "mild", "late"):
        power = {"early": 1.0, "mild": 0.5, "late": -0.25}[loss]
        weight = ((ends + 1) / len(t)) ** power
        e = e * weight * e.sum() / (weight * e).sum()
    ev = np.bincount(ends, weights=e, minlength=len(t))
    if loss == "pair":
        i, j = np.where((e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0))))
        wt = e.sum() / len(i)

    def fg(w):
        p = np.einsum("ij,j->i", x, w)
        if loss == "pair":
            v = p[j] - p[i]
            q = wt * expit(v)
            cost = wt * np.logaddexp(v, 0).sum()
            g = np.bincount(j, q, len(t)) - np.bincount(i, q, len(t))
        else:
            u = np.exp(p - p.max())
            r = u.cumsum()
            cost = (ev * (np.log(r) + p.max()) - e * p).sum()
            g = u * (ev / r)[::-1].cumsum()[::-1] - e
        return cost + 0.5 * alpha * (np.sum(w * w)), np.einsum("ij,i->j", x, g) + alpha * w

    fit = minimize(
        fg,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 150, "ftol": 1e-10},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.einsum("ij,j->i", z, fit.x)

def blockmodel(x, z, t, e, grid, alpha=200):
    a, b, ok = scale_fitted(x, z)
    tags = blocks(x)[ok]
    preds = {}
    for name, prior in grid.items():
        w = np.array([prior.get(c, 0) for c in tags])
        keep = w > 0
        preds[name] = ridge(
            a[:, keep] * w[keep],
            b[:, keep] * w[keep],
            t,
            e,
            prior.get("alpha", alpha),
            prior.get("loss", "cox"),
        )
    return preds

def treatment_features(root, split, x):
    def prior(name):
        frame = pd.read_csv(Path(root) / split / (name + ".csv"), dtype={ID: str}).set_index(ID)
        assert frame.index.isin(x.index).all()
        assert not frame.filter(regex="DAY$").gt(99).any().any()
        return frame

    med = prior("PriorMED")
    rad = prior("PriorRAD")
    extra = {}

    def add(name, s):
        extra["v5__" + name] = s.reindex(x.index).astype(float).fillna(0.0)

    start = (-med.PTMEDSTARTDAY).clip(lower=0)
    end = (-med.PTMEDENDDAY).clip(lower=0)
    dur = (start - end).clip(lower=0)
    first = start.eq(start.groupby(level=0).transform("max"))
    # Tied earliest start dates use the longest known duration of those courses.
    first_duration = dur.where(first).groupby(level=0).max()
    for h in (90, 365, 1095, 2920):
        add(f"first_{h}", np.exp(-first_duration / h))
    gaps = 90 * np.expm1(x[["hist__surgap", "hist__radgap", "hist__medgap"]])
    local = gaps.iloc[:, :2].min(axis=1)
    since_any = gaps.min(axis=1)
    age = 90 * np.expm1(x.base__diagnosis)
    for h in (30, 90, 180, 365, 730, 1460, 2920):
        add(f"alignment_{h}", np.exp(-(gaps["hist__medgap"] - since_any).abs() / h))
        add(f"dx_{h}", np.exp(-0.5 * ((np.log1p(age / 60) - np.log1p(h / 60)) / 0.45) ** 2))
        add(f"local_{h}", np.exp(-local / h - (age - local).clip(lower=0) / 365))

    for frame, columns in [
        (med, ["PTMEDSTARTDAY", "PTMEDENDDAY"]),
        (rad, ["RADIOSTARTDAY", "RADIOENDDAY"]),
    ]:
        for col in columns:
            add("missing_" + col, frame[col].isna().groupby(level=0).sum())
    return pd.DataFrame(extra, index=x.index, dtype=float)

def sequence_kernel(x, z, domain):
    extra = x.columns.str.startswith("v5__")
    if domain == 1:
        extra = extra & ~x.columns.str.startswith("v5__missing_")
    a, b, ok = scale_fitted(x.loc[:, extra], z.loc[:, extra])
    names = x.columns[extra][ok]
    weights = np.select(
        [
            names.str.startswith("v5__first_"),
            names.str.startswith("v5__alignment_"),
            names.str.startswith("v5__missing_"),
        ],
        [12.0, 4.0, 3.0],
        default=2.0,
    )
    features = np.vstack([a, b]) * np.sqrt(weights)
    return features.dot(features[: len(x)].T)

def visit_signals(root, split, x, cut=99):
    # All repeat readings on a given day are averaged before measuring change.
    def table(name, day):
        df = pd.read_csv(Path(root) / split / (name + ".csv"), dtype={ID: str})
        assert df[ID].isin(x.index).all() and df[day].dropna().le(99).all()
        df = df.loc[df[day].le(cut)].copy()
        cols = [col for col in df if col not in (ID, day)]
        df[cols] = df[cols].astype(float)
        return df.groupby([ID, day], as_index=False)[cols].mean()

    perf = table("ECOG", "ECOGDAY").groupby(ID).ECOG
    out = {"v6__range": perf.max() - perf.min()}
    ecg = table("ECG", "ECGDAY")
    for col, lo, hi in [
        ("QTCFTIME", 250, 650),
        ("QTINTERV", 200, 650),
        ("RRINTERV", 300, 2100),
        ("EGHEARTRAT", 30, 190),
    ]:
        data = ecg.loc[ecg[col].between(lo, hi), [ID, "ECGDAY", col]].set_index(ID)
        t = data.ECGDAY.clip(-7, 99) / 90
        delta = t - t.groupby(level=0).transform("mean")
        change = data[col] - data[col].groupby(level=0).transform("mean")
        den = (delta * delta).groupby(level=0).sum() + 0.12
        out["v6__slope" + col] = (change * delta).groupby(level=0).sum() / den
    return pd.DataFrame(out, index=x.index, dtype=float)

def contextual_kernel(x, z, h):
    n = len(x)
    a, b, ok = scale_fitted(x, z)
    tags = blocks(x)[ok]
    weights = np.array([h.get(k, 0) for k in tags])

    def group(keys):
        keep = np.isin(tags, keys)
        F = np.vstack([a[:, keep], b[:, keep]]) * weights[keep]
        return F.dot(F[:n].T)

    disease = group(["sites", "primary", "other", "tx"])
    status = group(["ec", "wt", "q0", "health", "status", "vital", "qol", "ecg"])

    def contrast(s):
        v = np.asarray(s, float)
        v = v - v[:n].mean()
        return v[:, None] * v[:n]

    frame = pd.concat([x, z])
    ag = contrast(frame.base__AGEGROUP.le(2))
    burden = contrast(frame.base__sites.ge(2))
    stage = contrast(frame.base__iv)
    return (ag + burden) * disease + (ag + stage) * status

def design(root, split):
    raw, x = read(root, split)
    x = intervals(root, split, extend(root, split, enhance(x)))
    assert not {ID, "STUDYTYPE", *TARGET}.intersection(x.columns)
    return raw, pd.concat(
        [x, treatment_features(root, split, x), visit_signals(root, split, x)], axis=1
    )

def candidates(x, z, t, e, domain):
    profile = ROBUST if domain == 2 else TRANSPORT
    stronger = dict(profile, hist=1.35, course=0.9)
    # Penalties scale with event count so the average-loss penalty stays fixed.
    ratio = e.sum() / 485.0
    grid = {
        "pair": dict(stronger, alpha=130 * ratio, loss="pair"),
        "cox": dict(stronger, alpha=270 * ratio, loss="mild"),
        "timing": dict(
            stronger, interval=0.30, density=0.50, time=0.60, alpha=270 * ratio, loss="mild"
        ),
    }
    p = blockmodel(x, z, t, e, grid)
    p["ensemble"] = 0.35 * p["pair"] + 0.15 * p["cox"] + 0.50 * p["timing"]
    assert np.isfinite(np.array(list(p.values()))).all()
    return p

def survival_targets(t, e):
    # Tied progressions share one KM step. Residual time mass is spread
    # uniformly on the remaining survival scale for a censored observation.
    u, inv = np.unique(t, return_inverse=True)
    risk = np.bincount(inv)[::-1].cumsum()[::-1]
    surv = np.cumprod(1 - np.bincount(inv, weights=e) / risk)[inv]
    normal = ndtri(0.01 + 0.98 * surv * (0.5 + 0.5 * e))
    row = (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0)))
    rank = (row.sum(axis=1) - row.sum(axis=0)) / len(t)
    return np.column_stack([normal, rank])

def matrices(x, z, profile):
    a, b, ok = scale_fitted(x, z)
    tags = blocks(x)[ok]
    w = np.array([profile.get(k, 0) for k in tags])
    a, b = a * w, b * w
    n = len(x)
    linear = np.vstack([a, b]).dot(a.T)
    kernels = {"linear": linear, "global": linear**2 / np.mean(np.diag(linear))}
    groups = dict(
        tumor=["sites", "primary", "other", "tx", "bins"],
        background=[
            "mh",
            "cm",
            "ae",
            "safety",
            "extra",
            "process",
            "schedule",
            "specific",
            "burden",
        ],
        history=[
            "hist",
            "course",
            "names",
            "time",
            "density",
            "detail",
            "interval",
            "sequence",
            "response",
            "epochs",
            "classx",
        ],
        status=[
            "ec",
            "q0",
            "qol",
            "vital",
            "wt",
            "health",
            "status",
            "trend",
            "trajectory",
            "ecg",
            "phys",
            "change",
        ],
    )
    for name, group in groups.items():
        keep = np.isin(tags, group) & (w > 0)
        if not keep.any():
            continue
        X = np.vstack([a[:, keep], b[:, keep]])
        K = X.dot(X[:n].T)
        scale = np.mean(np.diag(K))
        if scale < 1.0e-10:
            continue
        sq = cdist(X, X[:n], "sqeuclidean")
        kernels[name + "2"] = K**2 / scale
        kernels[name + "R"] = np.exp(-sq / (np.median(sq[:n]) + 1.0e-6)) * scale
    return kernels

def fitk(k, labels, lam):
    y = (labels - labels.mean(axis=0)) / labels.std(axis=0)
    n = len(y)
    coef = solve(k[:n] + lam * np.eye(n), y, assume_a="pos")
    return k[n:].dot(coef)

def hybrid(m, poly=0.3, rbf=0.6, weights=None, cross=0.0):
    k = m["linear"] + cross * m["global"]
    for name, v in m.items():
        if name[-1] in "R2":
            k += (
                (poly if name.endswith("2") else rbf)
                * (1 if weights is None else weights.get(name[:-1], 1))
                * v
            )
    return k

def time_curves(x):
    # Durations already use only the last recorded prior event by Day 99.
    gaps = 90 * np.expm1(x[["hist__surgap", "hist__radgap", "hist__medgap"]])
    local = gaps.iloc[:, :2].min(axis=1)
    any_gap = gaps.min(axis=1)
    diagnosis = 90 * np.expm1(x.base__diagnosis)
    f = {}
    for h in (60, 180, 365, 730, 1460, 2920):
        decay = np.exp(-local / h)
        f[f"local_decay_{h}"] = decay.fillna(0.0)
        f[f"local_peak_{h}"] = local / h * decay
        f[f"any_peak_{h}"] = any_gap / h * np.exp(-any_gap / h)
    for h in (30, 90, 180, 365, 730, 1095, 1825, 3650, 7300):
        f[f"dx_decay_{h}"] = np.exp(-diagnosis / h)
    return pd.DataFrame(f, index=x.index, dtype=float)

def history_kernel(x, z, profile):
    # Column selection and all scaling depend on training rows only.
    a, b, ok = scale_fitted(x, z)
    cols = x.columns[ok]
    use = cols.str.contains(
        "^base__AGEGROUP|^health__(?:worst|latest|ECOGmean)|BP|^time__rad|^time__sur"
    )
    w = np.array([profile.get(k, 0) for k in blocks(x)[ok][use]])
    original = np.vstack([a[:, use], b[:, use]]) * w
    tx = time_curves(x)
    a, b, ok = scale_fitted(tx, time_curves(z))
    factors = np.where(tx.columns[ok].str.startswith("local_"), 2.0, 1.0)
    curves = np.vstack([a, b]) * factors
    values = np.hstack([original, curves])
    return values.dot(values[: len(x)].T)

def follow_up_weights(t, e):
    # Heuristic label reliability, not inverse probability weighting.
    _, idx = np.unique(t, return_inverse=True)
    risk = np.bincount(idx)[::-1].cumsum()[::-1]
    survival = np.cumprod(1 - np.bincount(idx, weights=e) / risk)
    return np.where(e == 1, 1.0, np.maximum(0.05, 1 - survival[idx]))

def history_interactions(x, z, h, history, sequence, visits, domain):
    """Return V7 and V8 interaction components. All reference values come from x."""
    n = len(x)
    a, b, ok = scale_fitted(x, z)
    tags = blocks(x)[ok]
    weights = np.array([h.get(k, 0) for k in tags])
    frame = pd.concat([x, z])

    def group(*keys):
        mask = np.isin(tags, keys)
        features = np.vstack([a[:, mask], b[:, mask]]) * weights[mask]
        return features.dot(features[:n].T)

    def contrast(label):
        values = np.asarray(label, float)
        observed = np.isfinite(values[:n])
        if not observed.any():
            return np.zeros((len(values), n))
        values = np.nan_to_num(values - values[:n][observed].mean())
        return values[:, None] * values[:n]

    prior = group("hist", "names", "course", "time", "density", "interval")
    status = group("ec", "wt", "q0", "health", "status", "vital", "qol", "ecg")
    disease = group("primary", "tx", "other")
    sites = group("sites")
    reason = 5 * contrast(frame.hist__PTMEDREAS1.eq(1)) * (sequence + history)
    recent = 2 * contrast(frame.hist__medgap.lt(np.log1p(365 / 90))) * prior
    therapy = 2 * contrast(frame.base__THERAPY2.eq(1)) * visits
    grade = 2 * contrast(frame.base__grade.ge(3)) * (disease + status)
    previous = reason + recent + therapy + grade + visits
    # Capped continuous changes avoid hard splits on small measurement differences.
    functional = contrast(frame.health__worst.clip(0, 1)) * prior
    loss = contrast(frame.health__weight_loss.clip(0, 3) / 3) * (disease + sites + status)
    shared = recent + grade + functional + loss
    if domain == 2:
        # Only the registry route uses this interaction with event recording.
        event = contrast(frame.safety__CTCCOUNT.gt(0))
        current = shared + reason + visits + 2 * event * sites
    else:
        current = shared + 0.5 * reason + 0.5 * visits + status
    return previous, current

def kernel_inputs(x, z, t, e, domain):
    signals = x.columns.str.startswith("v6__")
    a, b, ok = scale_fitted(x.loc[:, signals], z.loc[:, signals])
    weights = np.where(x.columns[signals][ok] == "v6__range", 4.0, 2.0)
    features = np.vstack([a, b]) * np.sqrt(weights)
    visit_kernel = features.dot(features[: len(x)].T)
    x, z = x.loc[:, ~signals], z.loc[:, ~signals]
    sequence = sequence_kernel(x, z, domain)
    original = ~x.columns.str.startswith("v5__")
    x, z = x.loc[:, original], z.loc[:, original]
    linear = candidates(x, z, t, e, domain)["ensemble"]
    profile = ROBUST if domain == 2 else TRANSPORT
    h = dict(
        profile,
        hist=1.35,
        course=0.9,
        interval=0.3,
        density=0.5,
        time=0.6,
        ec=0.75,
        wt=0.4,
        q0=0.28,
        safety=0.2,
    )
    if domain == 2:
        h.update(mh=0.15, cm=0.05, ae=0.06)
    else:
        assert not {"mh", "cm", "ae", "process", "schedule", "specific"}.intersection(h)
    penalty = 650 * len(x) / 917
    targets = np.hstack(
        [survival_targets(np.minimum(t, day), e * (t <= day)) for day in [np.inf, 365, 1095]]
    )
    m = matrices(x, z, h)
    kernel = hybrid(m, weights={"tumor": 3})
    scores = (targets - targets.mean(0)) / targets.std(0)
    y = (0.7 * scores[:, ::2] + 0.3 * scores[:, 1::2]).dot([0.2, 0.2, 0.6])
    w = follow_up_weights(t, e)
    history = history_kernel(x, z, h)
    n = len(x)

    def fitted(K):
        coef = solve(
            K[:n] + np.diag(penalty * w.mean() / w), y - np.average(y, weights=w), assume_a="pos"
        )
        return 0.35 * linear + 0.65 * 1.45 * K[n:].dot(coef)

    v4 = fitted(kernel + history)
    broad = m["linear"] + history + sequence + 4 * contextual_kernel(x, z, h)
    old, current = history_interactions(x, z, h, history, sequence, visit_kernel, domain)
    v7 = fitted(broad + old)
    v8 = fitted(broad + current)
    if domain == 1:
        v8 = 0.75 * v8 + 0.25 * v4

    return broad + current, w, y, penalty, linear, v4, v7, v8, fitted

def make_additions(root, split, index):
    ID = "USUBJID"

    def read(name):
        g = pd.read_csv(Path(root) / split / (name + ".csv"), dtype={ID: str})
        assert g[ID].isin(index).all()
        assert not g.filter(regex="DAY$").gt(99).any().any()
        return g.astype({c: float for c in g if c != ID})

    g = read("PriorMED")
    last = g.PTMEDENDDAY.eq(g.groupby(ID).PTMEDENDDAY.transform("max"))
    a = g.loc[last].set_index(ID)
    f = {}
    for col, n in [("PTMEDNAM", 6), ("PTMEDSET", 3), ("PTMEDBRESP", 4), ("PTMEDREAS", 2)]:
        for k in range(1, n + 1):
            f[f"last__{col}{k}"] = a[col].eq(k).groupby(level=0).mean().reindex(index, fill_value=0)
    v = read("VS").groupby([ID, "VSTESTDAY"], as_index=False, sort=True).mean(numeric_only=True)
    for k, lo, hi in [
        ("WEIGHT", 25, 240),
        ("HRTRATE", 30, 190),
        ("SYSBP", 60, 250),
        ("DIABP", 25, 160),
    ]:
        v[k] = v[k].where(v[k].between(lo, hi))
    v["LOGWT"] = 100 * np.log(v.WEIGHT)
    v["PP"] = v.SYSBP - v.DIABP
    names = ["LOGWT", "HRTRATE", "SYSBP", "DIABP", "PP"]
    keys = [("vitalorder__" + a + "_" + b, a, b) for a, b in combinations(names, 2)]
    keys2 = ["slope__" + k for k in sorted([*names, "MAP", "RATIO", "RPP"])]
    v["RPP"] = v.SYSBP * v.HRTRATE / 1000
    v["RATIO"] = v.HRTRATE / v.SYSBP
    v["MAP"] = (v.SYSBP + 2 * v.DIABP) / 3
    rows = {}
    for uid, u in v.groupby(ID, sort=False):
        dd = np.clip(u.VSTESTDAY.to_numpy(float), -10, 99)
        partial = {}
        row = {}
        for name in [*names, "MAP", "RATIO", "RPP"]:
            z = u[name].to_numpy(float)
            ok = np.isfinite(z)
            if ok.sum() < 2:
                continue
            t = dd[ok]
            obs = z[ok]
            partial[name] = (t, obs)
            if t[-1] - t[0] >= 2:
                r, s = np.triu_indices(len(t), 1)
                row["slope__" + name] = np.median((obs[s] - obs[r]) / ((t[s] - t[r]) / 90 + 0.21))
        for key, l, r in keys:
            if l not in partial or r not in partial:
                continue
            t1, x1 = partial[l]
            t2, x2 = partial[r]
            ts = np.union1d(t1, t2)
            v1 = np.interp(ts, t1, x1)
            v2 = np.interp(ts, t2, x2)
            xx = v1 - v1[0]
            yy = v2 - v2[0]
            row[key] = 0.5 * np.sum(xx[:-1] * np.diff(yy) - yy[:-1] * np.diff(xx))
        rows[uid] = row
    paths = pd.DataFrame.from_dict(rows, orient="index").reindex(
        index=index, columns=[k for k, _, _ in keys] + keys2
    )
    return pd.concat([pd.DataFrame(f, index=index), paths], axis=1).astype(float)

def patient_panel(folder, split, index):
    from scipy.linalg import solve

    tables = {}
    for name, day in [
        ("VS", "VSTESTDAY"),
        ("ECOG", "ECOGDAY"),
        ("ECG", "ECGDAY"),
        ("QS1", "QSDAY"),
        ("QS2", "QSDAY"),
    ]:
        u = pd.read_csv(Path(folder) / split / (name + ".csv"), dtype={ID: str})
        assert u[ID].isin(index).all() and u[day].dropna().le(99).all()
        u = u.astype({k: float for k in u.columns if k != ID})
        u = u.groupby([ID, day], as_index=False, sort=True).mean(numeric_only=True)
        for k, lo, hi in [
            ("WEIGHT", 25, 240),
            ("HEIGHT", 110, 220),
            ("HRTRATE", 30, 190),
            ("SYSBP", 60, 250),
            ("DIABP", 25, 160),
            ("QTCFTIME", 250, 650),
            ("EGHEARTRAT", 30, 190),
            ("QTINTERV", 200, 650),
            ("RRINTERV", 300, 2100),
        ]:
            if k in u:
                u[k] = u[k].where(u[k].between(lo, hi))
        if name == "VS":
            u["BP"] = (u.SYSBP + 2 * u.DIABP) / 3
            u["WL"] = -100 * np.log(u.WEIGHT)
            u["HRindex"] = u.HRTRATE / u.SYSBP
        elif name == "ECOG":
            u["activity"] = u.ECOG
        elif name == "ECG":
            rr = u.RRINTERV.fillna(60000 / u.EGHEARTRAT)
            u["QTc"] = u.QTCFTIME.fillna(u.QTINTERV / (rr / 1000) ** (1 / 3))
            u["rate"] = u.EGHEARTRAT.fillna(60000 / rr)
        elif name == "QS1":
            u["QS1health"] = (200 - u.SCORE1 - u.SCORE2 + u.SCORE3) / 3
            u["QS1gap"] = u.SCORE1 - u.SCORE2
        else:
            u["QS2health"] = (100 - u.SCORE5 + u.SCORE4) * 0.5
        cols = {
            "VS": ["WL", "HRTRATE", "BP", "HRindex"],
            "ECOG": ["activity"],
            "ECG": ["QTc", "rate"],
            "QS1": ["QS1health", "QS1gap"],
            "QS2": ["QS2health"],
        }[name]
        tables[name] = {
            uid: (df[day].to_numpy(float), df[cols].to_numpy(float), cols)
            for uid, df in u.groupby(ID)
        }
    result = []
    times = np.array([0.0, 14.0, 28.0, 42.0, 56.0, 70.0, 84.0, 98.0])

    def kernel(a, b):
        sq = ((a[:, None] - b) / 32) ** 2
        return 2.0 + np.exp(-0.5 * sq) + (a[:, None] - 42) * (b - 42) / 3000.0

    for uid in index:
        f = {}
        obs = {}
        paths = {}
        for name, groups in tables.items():
            if uid not in groups:
                continue
            days, levels, names = groups[uid]
            obs[name] = days
            gaps = np.diff(days)
            for h in [7, 14, 21, 28]:
                phase = np.exp(days * 2j * np.pi / h)
                f[f"cadence{h}__{name}coh"] = np.abs(phase.mean())
                f[f"cadence{h}__{name}align"] = phase.mean().real
                f[f"cadence{h}__{name}offset"] = phase.mean().imag
            if len(gaps):
                f[f"irregular__{name}last"] = gaps[-1] / (5 + np.median(gaps))
                f[f"irregular__{name}accel"] = gaps[-1] - gaps[0]
                f[f"irregular__{name}entropy"] = -(
                    gaps / gaps.sum() * np.log(gaps / gaps.sum())
                ).sum()
                f[f"irregular__{name}break"] = np.abs(gaps - np.median(gaps)).mean()
                f[f"irregular__{name}miss"] = (99 - days[-1]) / (7 + np.median(gaps))
            for a, b in [(0, 13), (14, 27), (28, 41), (42, 55), (56, 83), (84, 99)]:
                f[f"phase{name}__{a}"] = int(np.sum((days >= a) & (days <= b)))
            for j, k in enumerate(names):
                z = levels[:, j]
                ok = np.isfinite(z)
                f["recording__" + k] = ok.mean()
                if not ok.any():
                    continue
                z = z[ok]
                ts = days[ok].clip(-15, 99)
                z0 = np.median(z)
                smooth = z0 + kernel(times, ts).dot(
                    solve(kernel(ts, ts) + np.eye(len(ts)) * 0.5, z - z0, assume_a="pos")
                )
                paths[k] = smooth
                f[f"level{name}__{k}"] = smooth.mean() if k != "WL" else smooth.mean() - smooth[0]
                f[f"current{name}__{k}"] = smooth[-1] if k != "WL" else smooth[-1] - smooth[0]
                if len(z) < 2:
                    continue
                slope = np.diff(smooth)
                for key, val in [
                    ("rate", smooth[-1] - smooth[0]),
                    ("rate0", smooth[2] - smooth[0]),
                    ("rate1", smooth[-1] - smooth[-3]),
                    ("peak", smooth.max() - smooth[0]),
                    ("mean", smooth.mean() - smooth[0]),
                    ("bend", slope[-1] - slope[0]),
                    ("fluct", abs(slope).sum() - abs(slope.sum())),
                    ("energy", np.sqrt(np.mean(slope * slope))),
                ]:
                    f[f"gp{key}__{k}"] = val
                f[f"innovation__{k}"] = np.mean(abs(z - z0 - np.interp(ts, times, smooth - z0)))
                if k == "WL":
                    loss = smooth - smooth[0]
                    for thr in [0, 1.5, 3.0]:
                        f[f"wldev__{thr}"] = np.maximum(loss - thr, 0.0).mean()
                        f[f"wlpos__{thr}"] = np.maximum(-loss - thr, 0.0).mean()
                    f["wlsplit__nominal"] = float(np.ptp(z) < 0.1)
                    f["wlsplit__later"] = np.mean(z == z[0])
                    f["wlsplit__obs"] = np.mean(np.diff(z) == 0)
        for a, b in combinations(obs, 2):
            h = np.abs(obs[a][:, None] - obs[b])
            f["aligned__" + a + b] = np.mean(h.min(axis=1) <= 1)
            f["difference__" + a + b] = abs(obs[a][-1] - obs[b][-1])
            f["coverage__" + a + b] = min(len(obs[a]), len(obs[b])) / max(len(obs[a]), len(obs[b]))
        group = ["activity", "WL", "QS1health", "QS2health", "HRTRATE", "rate"]
        zscores = []
        for m, sd in zip(group, [1.0, 3.0, 15.0, 15.0, 10.0, 10.0]):
            if m not in paths:
                continue
            zscores.append((paths[m] - paths[m][0]) / sd)
        if len(zscores) > 1:
            aa = np.array(zscores)
            for k, red in [
                ("mean", np.mean),
                ("max", np.max),
                ("min", np.min),
                ("median", np.median),
                ("dispersion", np.std),
            ]:
                z = red(aa, axis=0)
                f[f"common__{k}end"] = z[-1]
                f[f"common__{k}mean"] = z.mean()
                f[f"common__{k}peak"] = z.max()
        for a, b in combinations(group, 2):
            if a not in paths or b not in paths:
                continue
            za, zb = paths[a], paths[b]
            da, db = za - za[0], zb - zb[0]
            key = a + "_" + b
            f["codrift__" + key] = np.mean(da * db)
            f["lag__" + key] = np.mean(da[:-1] * db[1:] - db[:-1] * da[1:])
            f["disagree__" + key] = np.mean(np.sign(da * db))
        if "HRTRATE" in paths and "rate" in paths:
            diff = paths["HRTRATE"] - paths["rate"]
            f["pulsediff__mean"] = diff.mean()
            f["pulsediff__delta"] = diff[-1] - diff[0]
            f["pulsediff__abs"] = np.mean(abs(diff))
        result.append(f)
    return pd.DataFrame(result, index=index, dtype=float)

def representation(K):
    n = K.shape[1]
    # Double-center using only training examples.
    K = K - K[:n].mean(axis=0)
    K = K - K.mean(axis=1, keepdims=True)
    L = cholesky(K[:n] + 1.0e-5 * np.eye(n), lower=True)
    B = solve_triangular(L, K[n:].T, lower=True).T
    return L, np.ascontiguousarray(B)

def objective(theta, A, triplet, loss, temp, toward, scale):
    a, b, w = triplet
    eta = A.dot(theta)
    d = (eta[a] - eta[b]) / temp
    if loss == "logistic":
        z = np.logaddexp(-d, 0.0)
        gradient = -w * expit(-d) / temp
    elif loss == "sigmoid":
        z = expit(-d)
        gradient = -w * z * (1 - z) / temp
    elif loss == "probit":
        from scipy.special import ndtr

        z = ndtr(-d)
        gradient = -w * np.exp(-d * d / 2) / np.sqrt(2 * np.pi) / temp
    elif loss == "hinge":
        z = np.maximum(0.0, 1 - d)
        gradient = -(2 / temp) * w * z
        z = z * z
    else:
        raise ValueError(loss)
    ge = np.bincount(a, gradient, minlength=len(A)) - np.bincount(b, gradient, minlength=len(A))
    residual = theta - toward
    val = w.dot(z) + 0.5 * scale * residual.dot(residual)
    return val, A.T.dot(ge) + scale * residual

def fit(A, B, prior, setting):
    trip, loss, temp, ratio, offset = setting
    z = prior * offset
    result = minimize(
        objective,
        prior.copy(),
        args=(A, trip, loss, temp, z, ratio),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-8, "maxiter": 80},
    )
    if not result.success and result.nit < 75:
        raise RuntimeError(result.message)
    assert np.isfinite(result.fun)
    return B.dot(result.x)

def allpairs(u, v):
    a, b = np.where((v[:, None] == 1) & ((u[:, None] < u) | ((u[:, None] == u) & (v == 0))))
    weights = {
        "equal": np.ones_like(a, dtype=float),
        "long": 1 + u[a] / 700,
        "far": np.sqrt(1 + (u[b] - u[a]) / 365.0),
    }
    weights["shared"] = (
        0.5 * weights["long"] / weights["long"].mean()
        + 0.5 * weights["far"] / weights["far"].mean()
    )
    return {k: (a, b, w / w.sum()) for k, w in weights.items()}

def basis(days):
    # Piecewise-linear time basis on a signed asinh scale. Missing dates have a separate coordinate.
    x = np.asarray(days, dtype=float)
    knots = np.arcsinh(
        np.array([-3000, -730, -180, -30, 0, 30, 90, 180, 365, 730, 1460, 2920, 7000, 14000]) / 60.0
    )
    u = np.arcsinh(x / 60.0)
    grid = np.interp(np.nan_to_num(u), knots, np.arange(len(knots)))
    z = np.maximum(0.0, 1.0 - abs(grid[:, None] - np.arange(len(knots))))
    z[~np.isfinite(x)] = 0.0
    ans = np.column_stack([z, ~np.isfinite(x)])
    np.testing.assert_allclose(ans.sum(1), 1.0, atol=1.0e-10)
    return ans

def indicator(x, n):
    x = np.asarray(x, float)
    return np.column_stack([x == k for k in range(1, n + 1)] + [~np.isfinite(x)])

def outer(A, B):
    return (A[:, :, None] * B[:, None, :]).reshape(len(A), A.shape[1] * B.shape[1])

def course_features(root, split, index):
    def load(name):
        df = pd.read_csv(Path(root) / split / (name + ".csv"), dtype={ID: str})
        assert df[ID].isin(index).all()
        df = df.set_index(ID).astype(float)
        assert not df.filter(regex="DAY$").gt(99).any().any()
        return df

    med = load("PriorMED")
    sur = load("PriorSUR")
    first = med.PTMEDSTARTDAY.groupby(level=0).min()
    when = sur.SURGERYDAY - first.reindex(sur.index)
    span = (med.PTMEDENDDAY - med.PTMEDSTARTDAY).where(med.PTMEDENDDAY >= med.PTMEDSTARTDAY)
    parts = []

    def add(name, vectors, ids):
        assert np.isfinite(vectors).all()
        pos = index.get_indexer(ids)
        rows = np.zeros((len(index), vectors.shape[1]))
        np.add.at(rows, pos, vectors)
        counts = np.bincount(pos, minlength=len(rows))
        Z = rows / np.maximum(counts, 1.0)[:, None] ** 0.65
        parts.append(
            pd.DataFrame(Z, index=index, columns=[name + "__" + str(k) for k in range(Z.shape[1])])
        )

    add("mednamesetting", outer(indicator(med.PTMEDNAM, 6), indicator(med.PTMEDSET, 3)), med.index)
    residual = np.column_stack([sur.SURGERYRESIDIS == k for k in [0, 1, 98, 99]])
    add("surresidualfirst", outer(residual, basis(when)), sur.index)
    add("medresponseduration", outer(indicator(med.PTMEDBRESP, 4), basis(span)), med.index)
    return pd.concat(parts, axis=1)

def course_kernel(x, z):
    n = len(x)
    Z = np.zeros((len(x) + len(z), n))
    for k, g in [("mednamesetting", 8.0), ("surresidualfirst", 4.0), ("medresponseduration", 4.0)]:
        cols = x.columns[x.columns.str.startswith(k + "__")]
        block = np.vstack([x[cols].to_numpy(float), z[cols].to_numpy(float)])
        active = (abs(block[:n]) > 0.0001).sum(0) >= 8
        X = block[:, active]
        X = X - X[:n].mean(0)
        X = X / np.maximum(0.20, X[:n].std(0))
        Z += X.dot(X[:n].T) * (g / max(0.1, (X[:n] ** 2).sum() / n))
    return Z

def hierarchy_counts(raw):
    f = {}
    for source in ("MH", "SAE", "CTC"):
        u, v = [
            raw.filter(regex="^" + source + suffix + "_").fillna(0.0).to_numpy(float)
            for suffix in ["SOC", "HLG"]
        ]
        assert min(u.shape[1], v.shape[1]) >= 1
        assert np.isfinite(u).all() and np.isfinite(v).all() and min(u.min(), v.min()) >= 0.0
        f["hierarchy__" + source + "gap"] = np.log1p(u.sum(1)) - np.log1p(v.sum(1))
        f["hierarchy__" + source + "distinct"] = np.log1p((u > 0).sum(1)) - np.log1p((v > 0).sum(1))
        f["hierarchy__" + source + "max"] = np.log1p(u.max(1)) - np.log1p(v.max(1))
    return pd.DataFrame(f, index=raw.index, dtype=float)

def enrich(root, split):
    """Build patient-local covariates without assigning meanings to anonymized codes."""
    raw, main = design(root, split)
    prior = make_additions(root, split, main.index)
    panel = patient_panel(root, split, main.index)
    # Force stable columns, even when no patients have multiple visits in a particular table.
    names = [
        "WL",
        "HRTRATE",
        "BP",
        "HRindex",
        "activity",
        "QTc",
        "rate",
        "QS1health",
        "QS1gap",
        "QS2health",
    ]
    keep = ["levelVS__" + k for k in names[:4]] + ["gpfluct__" + k for k in names]
    keep += ["aligned__" + a + b for a, b in combinations(["VS", "ECOG", "ECG", "QS1", "QS2"], 2)]
    panel = panel.reindex(columns=keep)
    detail = hierarchy_counts(raw.drop(columns=TARGET, errors="ignore"))
    courses = course_features(root, split, main.index)
    F = pd.concat([main, prior, panel, detail, courses], axis=1)
    assert F.columns.is_unique and not {ID, "STUDYTYPE", *TARGET}.intersection(F)
    assert F.index.is_unique and F.index.equals(raw.index)
    return raw, F

def add_kernels(a, b, dm):
    n = len(a)
    A, B, ok = scale_fitted(a, b)
    F = np.vstack([A, B])
    tags = np.array([k.split("__")[0] for k in a.columns[ok]])
    new = {}
    for name in ["last", "vitalorder", "slope", "levelVS", "gpfluct", "aligned", "hierarchy"]:
        if name == "aligned" and dm == 1:
            continue
        X = F[:, tags == name]
        new[name] = X.dot(X[:n].T) / max(0.1, (X[:n] ** 2).sum() / n)
    return new

def pair_rank(K, w, y, lam, u, v, domain, mode=None, temp=0.33, reg=0.75, prior_weight=1.0):
    """Fit regularized smoothed concordance on all comparable training pairs."""
    n = len(u)
    A, B = representation(K)
    prior = A.T.dot(
        solve(K[:n] + np.diag(lam * w.mean() / w), y - np.average(y, weights=w), assume_a="pos")
    )
    if mode is None:
        mode = "long" if domain == 2 else "far"
    return fit(A, B, prior, (allpairs(u, v)[mode], "sigmoid", temp, reg, prior_weight))

def prepare(a, b, u, v, dm):
    if dm not in (1, 2):
        raise ValueError("Study type needs to be 1 or 2.")
    assert a.index.is_unique and not a.columns.duplicated().any()
    assert not {ID, "STUDYTYPE", *TARGET}.intersection(a.columns)
    assert set(a.columns) == set(b.columns) and len(a) == len(u) == len(v)
    assert np.isfinite(u).all() and (u > 99).all() and set(np.unique(v)) == {0, 1}
    b = b[a.columns]
    extra = a.columns.str.startswith(
        (
            "last__",
            "vitalorder__",
            "slope__",
            "gpfluct__",
            "levelVS__",
            "aligned__",
            "hierarchy__",
            "mednamesetting__",
            "surresidualfirst__",
            "medresponseduration__",
        )
    )
    new = add_kernels(a.loc[:, extra], b.loc[:, extra], dm)
    new["course"] = course_kernel(a, b)
    return kernel_inputs(a.loc[:, ~extra], b.loc[:, ~extra], u, v, dm), new

def ep_upper(P, h, bounds, tol=5.0e-7, maxiter=45, damping=0.7):
    n = len(h)
    tau = np.zeros(n)
    nu = np.zeros(n)
    J = np.eye(n)
    for it in range(maxiter):
        L = cho_factor(P + np.diag(tau), lower=True, check_finite=False)
        cov = cho_solve(L, J, check_finite=False)
        mean = cov.dot(h + nu)
        var = np.diag(cov)
        cavity = 1.0 / var - tau
        assert np.min(cavity) > 0
        mu = (mean / var - nu) / cavity
        sigma = 1 / np.sqrt(cavity)
        z = (bounds - mu) / sigma
        mills = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - log_ndtr(z))
        loc = mu - sigma * mills
        scale2 = sigma * sigma * np.maximum(1.0e-7, 1 - mills * (z + mills))
        new = np.maximum(0.0, 1 / scale2 - cavity)
        natural = loc / scale2 - mu * cavity
        err = max(np.max(abs(mean - loc)), np.max(abs(var - scale2)))
        if err < tol:
            break
        nu += damping * (natural - nu)
        tau += damping * (new - tau)
    assert err < tol and np.isfinite(mean).all() and (mean <= bounds + tol).all(), (
        err,
        it,
        z.min(),
        z.max(),
    )
    return mean, cov, tau, nu

def latent_observations(G, u, v, lam):
    """Integrate over the latent values below the observed right-censoring bounds."""
    y = -0.8 * np.log(np.maximum(1.0, u - 99.0) / 640.0)
    seen = v > 0
    n = len(u)
    K = G / lam
    Q = cho_solve(cho_factor(K[:n] + np.eye(n)), np.eye(n))
    if (~seen).any():
        P = Q[np.ix_(~seen, ~seen)]
        h = -Q[np.ix_(~seen, seen)].dot(y[seen])
        y[~seen] = ep_upper(P, h, y[~seen])[0]
    return K[n:].dot(Q.dot(y))

def gram(F, n):
    if F.shape[1] == 0:
        return np.zeros((len(F), n))
    assert np.isfinite(F).all()
    return F.dot(F[:n].T) / max(0.01, (F[:n] ** 2).sum() / n)

def subgroup(q):
    continuous = {
        "burden": [
            "base__AGEGROUP",
            "base__grade",
            "base__STAGEINIT",
            "base__sites",
            "base__diagnosis",
            "hist__medn",
            "hist__radn",
            "hist__surn",
            "hist__progressions",
        ],
        "prior": [
            "hist__surgap",
            "hist__medgap",
            "hist__radgap",
            "detail__medfirst",
            "detail__medduration",
            "detail__surfirst",
            "detail__radfirst",
            "detail__radduration",
            "course__ratiodur",
            "course__since",
        ],
        "state": [
            "health__worst",
            "health__ECOGmean",
            "health__bmi",
            "health__weight_change",
            "health__pulse",
            "vital__pulsepressuremean",
            "vital__SYSBPmean",
            "ecg__RRINTERVmean",
            "health__physical",
            "health__symptoms",
            "health__global",
            "trajectory__ECOGdiff",
            "trajectory__QTINTERVdiff",
            "trajectory__HRTRATEdiff",
            "trajectory__pulsepressurediff",
            "trajectory__WEIGHTdiff",
        ],
        "assessment": [
            "safety__CTCCOUNT",
            "safety__MHCOUNT",
            "safety__SAECOUNT",
            "safety__CMCOUNT",
            "hierarchy__CTCgap",
            "hierarchy__MHgap",
            "hierarchy__SAEgap",
            "hierarchy__CTCdistinct",
            "hierarchy__MHdistinct",
            "hierarchy__SAEdistinct",
        ],
    }
    continuous["state"] += [
        k
        for k in q.a.columns
        if k.startswith(("v6__", "levelVS__", "slope__", "gpfluct__", "vitalorder__"))
    ]
    if q.dm == 2:
        continuous["assessment"] += [
            k
            for k in q.a.columns
            if k.startswith("process__") and k.endswith(("visits", "last", "first"))
        ]
    return continuous

def curve_basis(A, B):
    n = len(A)
    W = np.vstack([A, B])
    rows = []
    for v in W.T:
        seen = np.isfinite(v)
        r = np.sort(v[:n][seen[:n]])
        if len(r) < 35 or len(np.unique(r)) < 3:
            continue
        u = (
            0.5
            * (np.searchsorted(r, v[seen], side="left") + np.searchsorted(r, v[seen], side="right"))
            / len(r)
        )
        # Truncated Brownian bridge covariance. Remove the fitted linear direction separately.
        s = np.arange(1, 7) * np.pi
        Z = np.sin(u[:, None] * s) / s
        X = np.c_[np.ones(len(u)), u - 0.5]
        count = len(r)
        linear = Z[:count].mean(axis=0)
        reduced = Z - X.dot(np.linalg.lstsq(X[:count], Z[:count], rcond=1.0e-10)[0])
        coords = np.zeros((len(W), 2 * len(s) + 2))
        coords[seen] = np.column_stack([Z - linear, reduced, u - 0.5, np.ones(len(u))])
        coords[:, -1] -= coords[:n, -1].mean()
        rows.append(coords)
    assert rows
    out = np.stack(rows, axis=1)
    return dict(
        raw=out[:, :, :6].reshape(len(W), -1),
        curve=out[:, :, 6:12].reshape(len(W), -1),
        rank=out[:, :, -2],
        missing=out[:, :, -1],
    )

def product_features(q):
    kernels = {}
    for category, cols in subgroup(q).items():
        feat = curve_basis(q.a[cols].to_numpy(float), q.b[cols].to_numpy(float))
        kernels[category] = gram(feat["curve"], q.n)
    prod = {}
    for name in ["state", "burden", "prior"]:
        H = kernels[name]
        R = sum(v for k, v in kernels.items() if k != name) / 3.0
        T = H * R
        prod[name] = T / np.diag(T).mean().clip(0.1)
    return prod

def research_fit(a, b, u, v, dm, include_reference=False, memory=None):
    """Experimental scores. Use only a disjoint test set for evaluation."""
    if a.index.intersection(b.index).size:
        raise ValueError("A validation patient is present in the training data.")
    u, v = np.asarray(u, float), np.asarray(v, float)
    if not ((u > 99.0).all() and np.isfinite(u).all() and set(np.unique(v)) == {0.0, 1.0}):
        raise ValueError("Unexpected event or follow-up.")
    (K, w, y, lam, linear, v4, v7, checkpoint, fit_base), new = prepare(a, b, u, v, dm)
    gains = {"last": 8.0, "vitalorder": 5.0, "slope": 2.0, "gpfluct": 2.0, "levelVS": 2.0}
    if dm == 2:
        gains["aligned"] = 4.0
    G = K + sum(g * new[k] for k, g in gains.items()) + 6.0 * new["hierarchy"] + new["course"]
    n = len(a)
    regression_penalty = lam * 1.5 if dm == 2 else lam
    reliability = w if dm == 2 else w**2
    coef = solve(
        G[:n] + np.diag(regression_penalty * reliability.mean() / reliability),
        y - np.average(y, weights=reliability),
        assume_a="pos",
    )
    f = 0.15 * linear + 0.85 * 1.45 * G[n:].dot(coef)
    if dm == 1:
        f = 0.75 * f + 0.25 * v4
    direct = pair_rank(G, w, y, regression_penalty, u, v, dm)
    fixed = 0.75 * f + 0.3125 * direct
    ep = latent_observations(G, u, v, lam)
    risk = 0.8 * fixed + 0.2 * 1.45 * ep
    results = dict(fixed=fixed, fixed_ep=risk)

    q = SimpleNamespace(n=n, dm=dm, a=a, b=b)
    H = sum(product_features(q).values()) / 3.0
    gain = 0.8 * 0.75 * (1.0 if dm == 2 else 0.75) * 0.85 * 1.45
    for amp in (45, 135):
        R = G + amp * H
        co = solve(
            R[:n] + np.diag(regression_penalty * reliability.mean() / reliability),
            y - np.average(y, weights=reliability),
            assume_a="pos",
        )
        results["smooth" + str(amp)] = risk + gain * (R[n:].dot(co) - G[n:].dot(coef))
        if amp == 45:
            results["smooth_early"] = results["smooth45"] + 0.14 * (
                latent_observations(R, u, v, lam) - R[n:].dot(co)
            )
        if amp == 135:
            results["strong_early"] = results["smooth135"] + 0.14 * (
                latent_observations(R, u, v, lam) - R[n:].dot(co)
            )
        if amp == (135 if dm == 2 else 45):
            if memory is not None:
                memory.update(
                    gram=R,
                    diagonal=regression_penalty * reliability.mean() / reliability,
                    coef=co,
                    multiplier=gain,
                )
            l, r = representation(R)
            rank = fit(
                l,
                r,
                l.T.dot(co),
                (allpairs(u, v)["long" if dm == 2 else "far"], "sigmoid", 0.33, 0.75, 1.0),
            )
            if memory is not None:
                memory.update(
                    response=y - np.average(y, weights=reliability),
                    lam=lam,
                    rank=rank,
                    latent=latent_observations(R, u, v, lam),
                )
            results["unified"] = (
                results["smooth" + str(amp)]
                + 0.25 * (rank - direct)
                + 0.29 * (latent_observations(R, u, v, lam) - ep)
            )
    if include_reference:
        original = fit_base(G)
        if dm == 1:
            original = 0.75 * original + 0.25 * v4
        prior = direct if dm == 1 else pair_rank(G, w, y, lam, u, v, dm)
        results.update(
            v4=v4, v7=v7, checkpoint=checkpoint, coupled=0.75 * original + 0.3125 * prior
        )
    if not np.isfinite(list(results.values())).all():
        raise ValueError("Nonfinite risk estimate.")
    return results

def calendar(step=1):
    slots = np.array([14, 28, 42, 56, 70, 84, 98])
    chance = np.array([0.56, 0.80, 0.42, 0.76, 0.16, 0.71, 0.12])
    offsets = np.arange(0, 29, step)
    err = np.arange(-15, 16)
    prob = 0.72 * softmax(-abs(err) / 1.20) + 0.28 * softmax(-abs(err) / 3.2)
    transition = []
    for h in slots:
        diff = offsets[None, :] - offsets[:, None]
        jump = np.where(
            diff > 0, 0.6 * np.exp(-diff / 7.0) + 0.4 * np.exp(-(((diff - 7.0) / 2.0) ** 2)), 0.0
        )
        j = jump / jump.sum(1, keepdims=True).clip(1.0e-10)
        share = 0.22 if h % 28 == 0 else 0.07
        T = j * share
        T += np.diag(1.0 - T.sum(1))
        transition.append(T)
    return slots, chance, offsets, err, prob, transition

def equations(days, cal):
    slots, p, offs, err, prob, T = cal
    pos = slots[:, None] + offs[None, :]
    gap = days[None, None, :] - pos[:, :, None]
    F = np.interp(gap, err, prob, left=0.0, right=0.0)
    visible = ((pos[:, :, None] + err <= 99) & (pos[:, :, None] + err > 0)).dot(prob)
    miss = 1.0 - p[:, None] * visible
    match = p[:, None, None] * F / 0.012
    return miss, match

def posterior(days, cal):
    slots, _, offs, _, _, T = cal
    days = np.asarray(days, int)
    assert np.all(np.diff(days) > 0) and np.all((days > 0) & (days <= 99))
    miss, match = equations(days, cal)
    n, m, k = len(days), len(offs), len(slots)
    forward = [np.zeros((m, n + 1))]
    forward[0][0, 0] = 1.0
    pending = []
    for r in range(k):
        old = T[r].T.dot(forward[-1])
        pending.append(old)
        new = old * miss[r, :, None]
        new[:, 1:] += np.cumsum(old, axis=1)[:, :-1] * match[r]
        forward.append(new)
    total = forward[-1].sum()
    assert np.isfinite(total) and total > 0
    right = np.ones((m, n + 1))
    state = np.zeros((k, m))
    joint = np.zeros((k, m, n))
    jumps = np.zeros(k)
    for r in reversed(range(k)):
        state[r] = (forward[r + 1] * right).sum(1) / total
        terms = match[r] * right[:, 1:]
        joint[r] = np.cumsum(pending[r], 1)[:, :-1] * terms / total
        back = right * miss[r, :, None]
        back[:, :-1] += np.cumsum(terms[:, ::-1], 1)[:, ::-1]
        same = (forward[r] * back * np.diag(T[r])[:, None]).sum() / total
        jumps[r] = 1.0 - same
        right = T[r].dot(back)
    np.testing.assert_allclose(state.sum(1), 1.0, rtol=0.0, atol=1.0e-11)
    np.testing.assert_allclose(total, right[0, 0], rtol=1.0e-11, atol=1.0e-11)
    assert (joint.sum((0, 1)) <= 1.0 + 1.0e-8).all() and (joint.sum((1, 2)) <= 1.0 + 1.0e-8).all()
    return state, joint, jumps, total

def summarize(days, markers, cal):
    slots, p, offs, err, prob, T = cal
    state, joint, jumps, _ = posterior(days, cal)
    residual = days[None, None, :] - slots[:, None, None] - offs[None, :, None]
    slotmatch = joint.sum((1, 2))
    absent = 1.0 - slotmatch
    direct = joint.sum((0, 1))
    expected = state.dot(offs)
    sd = np.sqrt(np.clip(state.dot(offs**2) - expected**2, 0.0, None))
    missing = absent.copy()
    # Do not call a slot missed when it would lie outside the observation window.
    visible = ((slots[:, None, None] + offs[None, :, None] + err) <= 99).dot(prob)
    missing = (state * visible).sum(1) - slotmatch
    missed = missing.clip(0, 1)
    f = {}

    def add(prefix, names, values):
        for k, r in zip(names, values):
            f[prefix + "__" + str(k)] = float(r)

    add("lag", slots, expected)
    add("lag", ["early", "middle", "later"], [jumps[:2].sum(), jumps[2:4].sum(), jumps[4:6].sum()])
    add(
        "lag",
        ["oneweek", "twoweek", "late", "sdearly", "sdlate", "near", "residual"],
        [
            state[3, offs >= 7].sum(),
            state[5, offs >= 14].sum(),
            expected[5] - expected[2],
            sd[1],
            sd[5],
            (joint * (abs(residual) <= 1)).sum() / max(1.0, direct.sum()),
            (joint * abs(residual)).sum() / max(1.0, direct.sum()),
        ],
    )
    add("coverage", slots, slotmatch)
    add(
        "coverage",
        ["late_missed", "early_seen", "late_seen", "gap", "drop", "mismatch", "surprise"],
        [
            missed[3:6].dot(p[3:6]),
            slotmatch[:3].sum(),
            slotmatch[3:].sum(),
            slotmatch[1] * missed[3],
            slotmatch[3] * missed[5],
            np.sum((1.0 - direct)[days > 42]),
            np.sum((1.0 - direct)[days <= 42]),
        ],
    )
    for key, v in markers.items():
        good = np.isfinite(v)
        val = np.nan_to_num(v)

        def avg(w):
            return float((w * val).sum()) / max(0.6, float(w[good].sum()))

        late = np.clip((days - 28.0) / 56.0, 0.0, 1.0)
        basic = avg(direct)
        add(
            "aligned",
            [
                key + "_recent",
                key + "_early",
                key + "_change",
                key + "_extra",
                key + "_late_extra",
                key + "_time",
            ],
            [
                avg(direct * late),
                avg(direct * (1.0 - late)),
                avg(direct * late) - avg(direct * (1.0 - late)),
                avg(1.0 - direct),
                avg(late * (1.0 - direct)),
                basic * expected[5] / 10.0,
            ],
        )
    return f

def losses(X, t, e, power=0.0):
    """Mean negative Cox partial log likelihood. Breslow risk sets include all tied dates."""
    order = np.argsort(-t, kind="stable")
    Z = X[order]
    u = t[order]
    v = e[order]
    ends = np.searchsorted(-u, -u, side="right") - 1
    v = v * ((ends + 1) / len(t)) ** power
    v = v / v.sum()
    events = np.bincount(ends, weights=v, minlength=len(t))

    def fun(theta):
        eta = Z.dot(theta)
        r = np.exp(eta - eta.max())
        H = r.cumsum()
        g = r * (events / H)[::-1].cumsum()[::-1] - v
        return float(events.dot(np.log(H)) + eta.max() - v.dot(eta)), Z.T.dot(g)

    return fun

def covariates(a, b):
    X, Z, ok = scale_fitted(a, b)
    keep = X.std(0) > 0.005
    U = np.vstack([X[:, keep], Z[:, keep]]).clip(-4.0, 4.0)
    assert np.isfinite(U).all() and U.shape[1] > 0
    return U / np.sqrt((U[: len(a)] ** 2).sum() / len(a))

def residual_cox(U, offset, t, e, penalty=0.08, power=0.0):
    n = len(t)
    design = np.column_stack([offset, U])
    fg = losses(design[:n], t, e, power)

    def objective(b):
        val, g = fg(np.r_[1.0, b])
        return val + 0.5 * penalty * b.dot(b), g[1:] + penalty * b

    opt = minimize(
        objective,
        np.zeros(U.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1.0e-7, "ftol": 1.0e-11, "maxiter": 125},
    )
    assert opt.success and np.isfinite(opt.x).all()
    return U[n:].dot(opt.x)

def timing(root, tag, index):
    # Only unique VS or ECOG dates after treatment start and through Day 99.
    frames = []
    for table, dcol in [("VS", "VSTESTDAY"), ("ECOG", "ECOGDAY")]:
        d = pd.read_csv(Path(root) / tag / (table + ".csv"), dtype={ID: str})[[ID, dcol]]
        assert d[ID].isin(index).all()
        assert d[dcol].dropna().le(99.0).all()
        frames.append(d.rename(columns={dcol: "day"}))
    rec = pd.concat(frames, ignore_index=True)
    rec = rec.loc[rec.day.gt(0)].drop_duplicates()
    obs = {k: np.sort(v.to_numpy(int)) for k, v in rec.groupby(ID).day}
    cal = calendar()
    clock = pd.DataFrame(
        [summarize(obs.get(k, np.zeros(0, int)), {}, cal) for k in index], index=index
    )
    return clock.filter(regex="^lag__")

def slope_fit(t, e, x):
    mu = x.mean()
    sd = x.std()
    if sd < 1.0e-8:
        raise ValueError("Constant inner score")
    fun = losses((x[:, None] - mu) / sd, t, e)

    def derivative(b):
        return fun(np.atleast_1d(b))[1][0]

    if derivative(0.0) >= 0.0:
        return 0.0
    if derivative(5.0) <= 0.0:
        return 5.0 / sd
    return brentq(derivative, 0.0, 5.0, xtol=1.0e-10) / sd

def adjust(t, e, inner, test, record_train, record_query, rate=0.25):
    """Use only the calibration fold data to fit slope, scales and Cox adjustment."""
    if record_train.index.intersection(record_query.index).size:
        raise ValueError("Overlapping participants")
    assert len(inner) == len(record_train) == len(t) == len(e) and len(test) == len(record_query)
    assert record_train.columns.equals(record_query.columns)
    c = slope_fit(t, e, inner)
    if c <= 1.0e-6:
        return test.copy()
    U = covariates(record_train, record_query)
    offset = c * (np.r_[inner, test] - inner.mean())
    correction = residual_cox(U, offset, t, e, penalty=0.08)
    return test + rate * correction / c

def expected_count(t, e, eta):
    # Breslow expected event counts. Evaluate progression before same-day censoring.
    order = np.argsort(t, kind="stable")
    dates, index, inv = np.unique(t[order], return_index=True, return_inverse=True)
    rr = np.exp(eta[order] - np.max(eta))
    den = rr[::-1].cumsum()[::-1][index]
    inc = np.bincount(inv, weights=e[order]) / den
    counts = np.zeros(len(t))
    counts[order] = rr * np.cumsum(inc)[inv]
    np.testing.assert_allclose(counts.sum(), e.sum(), rtol=0.0, atol=1.0e-7)
    return counts

def progression_strata(x, method="trajectory"):
    first = x.trajectory__ECOGfirst.ge(1).to_numpy(int)
    last = x.health__latest.ge(1).to_numpy(int)
    sites = x.base__sites.ge(2).to_numpy(int)
    if method == "last":
        return 2 * last + sites
    if method not in ("trajectory", "explicit"):
        raise ValueError("Unrecognized status definition")
    bucket = 2 * first + last
    if method == "explicit":
        bucket[x.health__worst.isna().to_numpy()] = 4
    return 2 * bucket + sites

def progression_fit(a, b, u, v, inner, scores, dm, prior=150.0):
    """Adjustment from cross-fitted log-risk. The late assessment cannot postdate Day 99."""
    if a.index.intersection(b.index).size or not a.index.is_unique:
        raise ValueError("Overlapping training and validation rows or repeated training rows")
    if len(u) != len(v) or len(u) != len(a) or prior <= 0.0:
        raise ValueError("Invalid training dimensions or shrinkage")
    base = "smooth135" if dm == 2 else "smooth45"
    revised = "strong_early" if dm == 2 else "unified"

    def rates(k):
        q = inner[k]
        if len(q) != len(a) or not np.isfinite(q).all():
            raise ValueError("Missing or invalid predictions")
        scale = slope_fit(u, v, q)
        if scale < 1.0e-6:
            return dict.fromkeys(["last", "trajectory", "explicit"], np.zeros(len(b)))
        expected = expected_count(u, v, scale * (q - q.mean()))
        changes = {}
        for name in ("last", "trajectory", "explicit"):
            code = progression_strata(a, name)
            delta = np.bincount(code, weights=v - expected, minlength=10)
            denom = np.bincount(code, weights=expected, minlength=10)
            changes[name] = np.log1p(delta / (prior + denom))[progression_strata(b, name)] / scale
        return changes

    q0 = rates(base)
    q1 = rates(revised)
    return dict(
        trajectory=scores[base] + q0["trajectory"],
        last_status=scores[base] + q0["last"],
        separate_unknown=scores[base] + q0["explicit"],
        course_core=scores["core"] + q1["trajectory"],
        timed_trajectory=scores["schedule"] + q0["trajectory"],
        timed_course=scores["cox_corrected"] + q1["trajectory"],
        no_calendar=scores["core"] + q1["explicit"],
    )

def panel(index, root="data", tag="train"):
    ID = "USUBJID"
    grid = np.array([0.0, 21.0, 35.0, 49.0, 63.0, 77.0, 89.0])
    arrays = []
    for table, when in [
        ("ECOG", "ECOGDAY"),
        ("VS", "VSTESTDAY"),
        ("QS1", "QSDAY"),
        ("QS2", "QSDAY"),
        ("ECG", "ECGDAY"),
    ]:
        u = pd.read_csv(Path(root) / tag / (table + ".csv"), dtype={ID: str})
        assert u[ID].isin(index).all() and (u[when].dropna() <= 99).all()
        if u.empty or u[when].isna().all():
            # Header-only tables have object-typed columns in pandas. Preserve channel order.
            width = {"ECOG": 1, "VS": 4, "QS1": 3, "QS2": 2, "ECG": 2}[table]
            arrays.extend(np.full((len(index), 8), np.nan) for _ in range(width))
            continue
        for c, low, high in [
            ("WEIGHT", 25, 240),
            ("HRTRATE", 30, 190),
            ("SYSBP", 60, 250),
            ("DIABP", 25, 160),
            ("QTCFTIME", 250, 650),
            ("EGHEARTRAT", 30, 190),
            ("QTINTERV", 200, 650),
            ("RRINTERV", 300, 2100),
        ]:
            if c in u:
                u[c] = u[c].where(u[c].between(low, high))
        u = u.groupby([ID, when], as_index=False, sort=True).mean(numeric_only=True)
        a = index.get_indexer(u[ID])
        b = np.searchsorted(grid, u[when], side="left")

        def feature(s):
            x = s.to_numpy(float)
            ok = np.isfinite(x)
            idx = a[ok] * 8 + b[ok]
            values = np.bincount(idx, weights=x[ok], minlength=len(index) * 8)
            cnt = np.bincount(idx, minlength=len(values))
            z = values / cnt.clip(1.0)
            z[cnt == 0] = np.nan
            arrays.append(z.reshape(-1, 8))

        if table == "ECOG":
            feature(u.ECOG)
        elif table == "VS":
            first = u.groupby(ID).WEIGHT.transform("first")
            feature(-100.0 * np.log(u.WEIGHT / first))
            feature(u.HRTRATE)
            feature(-(u.SYSBP + 2.0 * u.DIABP) / 3.0)
            feature(u.SYSBP - u.DIABP)
        elif table == "ECG":
            rr = u.RRINTERV.fillna(60000.0 / u.EGHEARTRAT)
            feature(u.EGHEARTRAT.fillna(60000.0 / rr))
            feature(u.QTCFTIME.fillna(u.QTINTERV / (rr / 1000.0) ** (1 / 3)))
        elif table == "QS1":
            feature(-u.SCORE1)
            feature(-u.SCORE2)
            feature(u.SCORE3)
        else:
            feature(u.SCORE4)
            feature(-u.SCORE5)
    return np.stack(arrays, axis=2)

def scaled(raw, n, include_observed=False):
    first = raw[:n]
    ok = np.isfinite(first).sum((0, 1)) >= 50
    low, high = np.nanquantile(first[:, :, ok], [0.01, 0.99], axis=(0, 1))
    v = raw[:, :, ok].clip(low, high)
    z = (v - np.nanmean(v[:n], axis=(0, 1))) / np.nanstd(v[:n], axis=(0, 1)).clip(0.001)
    if include_observed:
        present = np.isfinite(z).astype(float)
        # Capture variation in assessment coverage relative to each time bin.
        v = present - present[:n].mean(0)
        z = np.concatenate((z, 1.15 * v[:, :, [0, 1, 5, 10]]), axis=2)
    return np.where(np.isfinite(z), z.clip(-3.5, 3.5), np.nan)

def emissions(feature, mu, var):
    # Gaussian terms shared across components cancel. Missing cells contribute no evidence.
    a, b, p = feature.shape
    X = feature.reshape(-1, p)
    seen = np.isfinite(X).astype(float)
    net = np.nan_to_num(X).dot((mu / var).T) - 0.5 * seen.dot((mu**2 / var).T)
    return net.reshape(a, b, -1)

def smooth(net, pi, T):
    n, b, k = net.shape
    y = np.exp(net - net.max(axis=2, keepdims=True))
    a = np.empty_like(y)
    beta = np.ones_like(y)
    a[:, 0] = y[:, 0] * pi
    a[:, 0] /= a[:, 0].sum(1, keepdims=True)
    for r in range(1, b):
        forward = a[:, r - 1].dot(T) * y[:, r]
        a[:, r] = forward / forward.sum(1, keepdims=True)
    for r in range(b - 2, -1, -1):
        history = (beta[:, r + 1] * y[:, r + 1]).dot(T.T)
        beta[:, r] = history / history.sum(1, keepdims=True)
    smooth = a * beta
    smooth /= smooth.sum(2, keepdims=True)
    # Sum adjacent transition posteriors over intervals per person.
    next_weight = y[:, 1:] * beta[:, 1:]
    numer = a[:, :-1].reshape(-1, k)
    right = next_weight.reshape(-1, k)
    den = (numer.dot(T) * right).sum(1)
    hops = T * np.einsum(
        "ntk,ntj->nkj", a[:, :-1], (right / den[:, None]).reshape(n, b - 1, k), optimize=False
    )
    return smooth, hops

def infer(features, params):
    pi, T, mu, var = params
    return smooth(emissions(features, mu, var), pi, T)

def center(X, n):
    X = X - X[:n].mean(0)
    return X / np.sqrt((X[:n] ** 2).sum() / n).clip(0.01)

def tensor(A, B):
    return (A[:, :, None] * B[:, None, :]).reshape(len(A), -1)

def profiles(X, mode="steady", steps=16, strength=60.0):
    """Fixed, nonrandom initial state means. No labeled outcomes are used in this function."""
    m = np.array(
        [
            [-0.45, -0.12, 0.0, -0.5, 0.5, -0.5, -0.5, -0.5, -0.45, -0.35, 0.0, 0.0],
            [-0.64, 0.0, -0.2, 0.28, -0.35, 0.0, 0.0, 0.0, 0.0, 0.1, -0.25, 0.0],
            [0.67, 0.25, 0.13, 0.2, -0.12, 0.62, 0.7, 0.63, 0.4, 0.3, 0.2, 0.0],
        ]
    )
    if mode == "health":
        m[:, 3:5] = 0.0
        m[:, 10:] = 0.0
    if mode == "autonomic":
        m[:, 5:10] = 0.0
    mu = m.copy()
    var = np.ones(12)
    prior = np.eye(3) * 60.0 + 3.0
    T = prior / prior.sum(1, keepdims=True)
    pi = np.full(3, 1.0 / 3.0)
    n, L, p = X.shape
    obs = X.reshape(-1, p)
    seen = np.isfinite(obs).astype(float)
    z = np.nan_to_num(obs)
    for step in range(steps):
        g, H = smooth(emissions(X, mu, var), pi, T)
        pi = g[:, 0].sum(0) + 6.0
        pi /= pi.sum()
        T = H.sum(0) + prior
        T /= T.sum(1, keepdims=True)
        resp = g.reshape(-1, 3)
        w = resp.T.dot(seen)
        stat = resp.T.dot(z)
        mu = (stat + strength * m) / (w + 28.0 + strength)
        var = ((z * z).sum(0) + ((mu * w - 2.0 * stat) * mu).sum(0) + 120.0) / (seen.sum(0) + 120.0)
        var = var.clip(0.45, 1.6)
    return pi, T, mu, var

def feature(X, n, params):
    P, H = infer(X, params)
    later = P[:, 5:].mean(1)
    final = 0.5 * later + 0.5 * P[:, -1]
    full = np.column_stack([P[:, 0], final, later - P[:, :3].mean(1), H.reshape(len(P), -1) / 5.0])
    start = emissions(X, *params[2:])
    # Ignores ordering entirely. Sum all emission evidence as if the state did not change.
    net = start.sum(1) + np.log(params[0])
    stationary = np.exp(net - net.max(1, keepdims=True))
    stationary /= stationary.sum(1, keepdims=True)
    return dict(
        full=center(full, n),
        late=center(final, n),
        steady=center(stationary, n),
        mean=center(P.mean(1), n),
    )

def correction(A, W, n, offset, u, v, penalty=0.13, power=0.0):
    U = center(tensor(A, center(W, n)), n)
    return residual_cox(U, offset, u, v, penalty=penalty, power=power)

def state_frame(root, tag, index):
    panel_raw = panel(index, root, tag)
    assert panel_raw.shape == (len(index), 8, 12)
    return pd.DataFrame(panel_raw.reshape(len(index), 96), index=index)

def learn(X, k, seed, steps=14):
    n, b, p = X.shape
    pi = np.full(k, 1.0 / k)
    prior = np.eye(k) * 60.0 + 3.0
    T = prior / prior.sum(1, keepdims=True)
    rng = np.random.default_rng(seed)
    direction = np.ones(p)
    direction[[3, 4, 11]] = 0.15
    if p > 12:
        direction[12:] = -0.1
    mu = np.linspace(-0.9, 1.1, k)[:, None] * direction + rng.normal(scale=0.21, size=(k, p))
    var = np.ones(p)
    F = X.reshape(-1, p)
    seen = np.isfinite(F).astype(float)
    z = np.nan_to_num(F)
    for step in range(steps):
        g, H = infer(X, (pi, T, mu, var))
        pi = g[:, 0].sum(0) + 6.0
        pi /= pi.sum()
        T = H.sum(0) + prior
        T /= T.sum(1, keepdims=True)
        resp = g.reshape(-1, k)
        w = resp.T.dot(seen)
        stat = resp.T.dot(z)
        mu = stat / (w + 28.0)
        var = ((z * z).sum(0) + ((mu * w - 2.0 * stat) * mu).sum(0) + 120.0) / (seen.sum(0) + 120.0)
        var = var.clip(0.45, 1.6)
    return pi, T, mu, var

def refine(X, m):
    mu = m.copy()
    var = np.ones(12)
    prior = np.eye(3) * 60.0 + 3.0
    T = prior / prior.sum(1, keepdims=True)
    pi = np.full(3, 1.0 / 3.0)
    n, L, p = X.shape
    obs = X.reshape(-1, p)
    seen = np.isfinite(obs).astype(float)
    z = np.nan_to_num(obs)
    for step in range(16):
        g, H = smooth(emissions(X, mu, var), pi, T)
        pi = g[:, 0].sum(0) + 6.0
        pi /= pi.sum()
        T = H.sum(0) + prior
        T /= T.sum(1, keepdims=True)
        resp = g.reshape(-1, 3)
        w = resp.T.dot(seen)
        stat = resp.T.dot(z)
        mu = (stat + 60.0 * m) / (w + 88.0)
        var = ((z * z).sum(0) + ((mu * w - 2.0 * stat) * mu).sum(0) + 120.0) / (seen.sum(0) + 120.0)
        var = var.clip(0.45, 1.6)
    return pi, T, mu, var

def time_basis(k=2):
    day = np.array([0.0, 14.0, 28.0, 42.0, 56.0, 70.0, 83.0, 95.0])
    t = day / 49.5 - 1.0
    return np.column_stack((np.ones(len(t)), t, 1.5 * t * t - 0.5))[:, :k]

def sufficient(z, B):
    ok = np.isfinite(z)
    masks, back = np.unique(ok.reshape(len(z), -1), axis=0, return_inverse=True)
    mask = masks.reshape(-1, *ok.shape[1:]).astype(float)
    M = np.einsum("ntp,ta,tb->npab", mask, B, B)
    R = np.einsum("ntp,ta->npa", np.nan_to_num(z), B)
    return R, M, back, mask

def effect_posterior(coefficients, var, noise):
    R, M, inv, mask = coefficients
    n, p, k = R.shape
    d = p * k
    precision = np.broadcast_to(np.linalg.inv(var), (len(M), d, d)).copy()
    for j in range(p):
        loc = slice(j * k, (j + 1) * k)
        precision[:, loc, loc] += M[:, j] / noise[j]
    V = np.linalg.inv(precision)
    J = V[inv]
    h = (R / noise[None, :, None]).reshape(n, d)
    u = np.einsum("nwx,nx->nw", J, h)
    return u, J

def effect_fit(z, B, steps=9, shrink=65.0):
    n, b, p = z.shape
    k = B.shape[1]
    obs = np.isfinite(z)
    mean0 = np.nan_to_num(z).sum(0) / (obs.sum(0) + 20.0)
    D = z - mean0
    stat = sufficient(D, B)
    template = np.diag(np.tile([0.55, 0.14, 0.045][:k], p))
    var = template.copy()
    noise = np.full(p, 0.48)
    count = obs.sum((0, 1))
    seen = np.where(obs, D, 0.0)
    for r in range(steps):
        u, V = effect_posterior(stat, var, noise)
        var = (u.T.dot(u) + V.sum(0) + shrink * template) / (n + shrink)
        mean = np.einsum("npa,ta->ntp", u.reshape(n, p, k), B)
        err = ((seen - mean) ** 2 * obs).sum((0, 1))
        m = stat[1]
        back = stat[2]
        diag = np.stack([V[:, k * j : k * (j + 1), k * j : k * (j + 1)] for j in range(p)], axis=1)
        extra = np.einsum("npij,npij->p", diag, m[back])
        noise = ((err + extra + 35.0 * 0.48) / (count + 35.0)).clip(0.05, 1.3)
    assert np.isfinite(var).all() and np.linalg.eigvalsh(var).min() > 1.0e-6
    return mean0, var, noise

def infer_mixed(z, B, prior):
    mean0, var, noise = prior
    stat = sufficient(z - mean0, B)
    u, V = effect_posterior(stat, var, noise)
    n, b, p = z.shape
    k = B.shape[1]
    traj = np.einsum("npa,ta->ntp", u.reshape(n, p, k), B)
    diag = np.stack([V[:, k * j : k * (j + 1), k * j : k * (j + 1)] for j in range(p)], axis=1)
    vv = np.einsum("npab,ta,tb->ntp", diag, B, B)
    # Continuous functions use the observed time grid as integration weights.
    T = np.kron(np.eye(p), B)
    w, R = np.linalg.eigh(T.dot(var).dot(T.T))
    Q = R[:, ::-1][:, : p * k]
    scores = u.dot(T.T.dot(Q))
    final = u.reshape(n, p, k).sum(2)
    return dict(
        current=final,
        mean=traj.mean(1),
        slopes=u.reshape(n, p, k)[:, :, 1],
        mixed=u,
        variance=vv[:, -1],
        components=scores,
        change=traj[:, -1] - traj[:, 0],
        smooth=traj + mean0,
        person=traj,
        uncertainty=vv,
    )

def projections(z, n, k=2):
    B = time_basis(k)
    params = effect_fit(z[:n], B)
    return infer_mixed(z, B, params)

def observations(raw, levels=3):
    score = raw[:, :, 0]
    seen = np.isfinite(score)
    # Average recorded ECOG scores have very few ties at a half. Split the mass.
    val = np.nan_to_num(score).clip(0, levels - 1)
    a = np.maximum(0.0, 1.0 - np.abs(np.arange(levels) - val[:, :, None]))
    a *= seen[:, :, None]
    return a

def fit_profile(
    X,
    cat,
    n,
    steps=16,
    meter=1.0,
    question=1.0,
    health=False,
    prior_weight=60.0,
    missing=0.0,
    sticky=60.0,
    initial=None,
):
    if initial is None:
        m = profiles(X[:n], mode="health" if health else "steady", steps=0)[2]
    else:
        m = np.asarray(initial, float).copy()
    levels = cat.shape[2]
    states = len(m)
    mean = m.copy()
    var = np.ones(X.shape[2])
    mu0 = np.array([[0.74, 0.23, 0.03], [0.89, 0.1, 0.01], [0.21, 0.57, 0.22]])
    if levels > 3:
        mu0 = np.column_stack([mu0[:, :2], mu0[:, 2] * 0.86, mu0[:, 2] * 0.14])
    assert states == 3 and levels in [3, 4]
    prior = mu0 * prior_weight + 1.0
    prob = prior / prior.sum(1, keepdims=True)
    pi = np.full(states, 1.0 / states)
    transition = np.eye(states) * sticky + 3.0
    T = transition / transition.sum(1, keepdims=True)
    b = X.shape[1]
    p = X.shape[2]
    seen = np.isfinite(X).astype(float)
    z = np.nan_to_num(X)
    flat = z[:n].reshape(-1, p)
    seen0 = seen[:n].reshape(-1, p)
    count = seen0.sum(0)
    second = (flat**2).sum(0)
    weight = np.ones(p)
    weight[0] = 0.0
    weight[5:10] = question
    if missing:
        indicators = seen[:, :, [0, 1, 5, 8, 10]]
        obs = indicators[:n].mean(0).clip(0.01, 0.99)
        observed = np.broadcast_to(obs[None], (states, *obs.shape)).copy()

    def infer_emissions(q):
        # Fractionally weighted Gaussian likelihoods.
        E = np.einsum("ntp,kp->ntk", z[:q], mean * weight / var) - 0.5 * np.einsum(
            "ntp,kp->ntk", seen[:q], mean**2 * weight / var
        )
        E += meter * np.einsum("ntc,kc->ntk", cat[:q], np.log(prob))
        if missing:
            E += missing * (
                np.einsum("ntp,ktp->ntk", indicators[:q], np.log(observed))
                + np.einsum("ntp,ktp->ntk", 1.0 - indicators[:q], np.log1p(-observed))
            )
        return E

    for _ in range(steps):
        P, H = smooth(infer_emissions(n), pi, T)
        pi = P[:, 0].sum(0) + 6.0
        pi /= pi.sum()
        T = H.sum(0) + transition
        T /= T.sum(1, keepdims=True)
        resp = P.reshape(-1, states)
        w = resp.T.dot(seen0)
        stat = resp.T.dot(flat)
        mean = (stat + prior_weight * m) / (w + 28.0 + prior_weight)
        var = ((second + ((mean * w - 2.0 * stat) * mean).sum(0) + 120.0) / (count + 120.0)).clip(
            0.45, 1.6
        )
        prob = resp.T.dot(cat[:n].reshape(-1, levels)) + prior
        prob /= prob.sum(1, keepdims=True)
        if missing:
            observed = (np.einsum("ntk,ntp->ktp", P, indicators[:n]) + 40.0 * obs[None]) / (
                P.sum(0).T[:, :, None] + 40.0
            )
    E = infer_emissions(len(X))
    P, H = smooth(E, pi, T)
    return P, H

def forms(P, H, n):
    early = P[:, :3].mean(1)
    late = 0.5 * (P[:, 5:].mean(1) + P[:, -1])
    return dict(
        late=center(late, n),
        mean=center(P.mean(1), n),
        start=center(early, n),
        trend=center(late - early, n),
        joint=center(np.c_[early, late, late - early], n),
        movement=center(H.reshape(len(P), -1), n),
    )

def cox_stats(Z, offset, t, e):
    """Derivatives of total negative partial log likelihood with Breslow ties."""
    n = len(t)
    Z = Z[:n]
    order = np.argsort(-t, kind="stable")
    U = Z[order]
    o = offset[:n][order]
    v = e[order]
    x = t[order]
    ends = np.searchsorted(-x, -x, side="right") - 1
    knots, which = np.unique(ends, return_inverse=True)
    total = np.bincount(which, weights=v)
    event = total > 0
    N = total[event]
    K = knots[event]
    sumU = U.T.dot(v)

    def loss(b):
        eta = o + U.dot(b)
        shift = eta.max()
        r = np.exp(eta - shift)
        R = np.cumsum(r)[K]
        a = (r[:, None] * U).cumsum(axis=0)[K] / R[:, None]
        val = N.dot(np.log(R)) + shift * N.sum() - eta.dot(v)
        grad = N.dot(a) - sumU
        expected = np.zeros(n)
        expected[K] = N / R
        expected = r * np.cumsum(expected[::-1])[::-1]
        h = U.T.dot(U * expected[:, None]) - a.T.dot(a * N[:, None])
        assert np.isfinite(val) and np.isfinite(grad).all() and np.isfinite(h).all()
        return val, grad, h

    return loss

def solve_penalty(fn, prec, b0, target=None):
    if target is None:
        target = np.zeros_like(b0)
    b = b0.copy()
    for _ in range(50):
        value, g, H = fn(b)
        g += prec * (b - target)
        H.flat[:: len(b) + 1] += prec
        step = solve(H, g, assume_a="pos", check_finite=False)
        if abs(step).max() < 2.0e-9:
            break
        scale = 1.0
        old = value + 0.5 * prec * np.sum((b - target) ** 2)
        while scale > 1.0e-6:
            z = b - scale * step
            if (
                fn(z)[0] + 0.5 * prec * np.sum((z - target) ** 2)
                <= old - 0.05 * scale * g.dot(step) + 1.0e-10
            ):
                break
            scale *= 0.5
        b = z
    delta = b - target
    value, g, H = fn(b)
    assert np.abs(g + prec * delta).max() < 1.0e-5
    logdet = np.log1p(np.linalg.eigvalsh(H) / prec).sum()
    return b, -value - 0.5 * ((prec * delta).dot(delta) + logdet)

def interval_risks(q, X, b0, cuts, prior=0.13):
    order = np.searchsorted(cuts, q.t, side="left")
    t, e, n = q.t, q.e, q.n
    # If multiple failures share one observed date, they do not form comparable pairs.
    times, idx = np.unique(t, return_inverse=True)
    cases = np.bincount(idx, weights=e)
    waiting = np.bincount(idx)[::-1].cumsum()[::-1]
    eps = np.exp(q.offset[:n])
    amount = np.bincount(idx, weights=eps)[::-1].cumsum()[::-1]
    increment = cases / amount
    C = np.cumsum(increment) - increment * 0.5
    Q = np.exp(q.offset[n:]).clip(0.01, 100.0)
    parts = []
    events = []
    pairs = []
    individual = []
    for s in range(len(cuts) + 1):
        ind = order == s
        mark = e * ind
        if mark.sum() == 0:
            continue
        loss = cox_stats(X, q.offset, t, mark)
        b, _ = solve_penalty(loss, prior * e.sum(), b0, b0)
        parts.append(X[n:].dot(b))
        events.append(mark.sum())
        weights = mark * (waiting[idx] - cases[idx])
        pairs.append(weights.sum())
        # Approximate expected probability of each event window for a given risk.
        w = np.exp(-Q[:, None] * C[None, :]) * increment
        w *= np.searchsorted(cuts, times, side="left") == s
        individual.append(w.dot((waiting - cases) / n))
    R = np.column_stack(parts)
    w = np.column_stack(individual)
    return dict(
        events=np.average(R, axis=1, weights=events),
        pairs=np.average(R, axis=1, weights=pairs),
        patient=(R * w).sum(1) / w.sum(1).clip(1.0e-10),
    )

def correction_sets(q, design, penalty=0.13, split=365.0, time_penalty=0.13):
    U = design
    n = q.n
    fn = cox_stats(U, q.offset, q.t, q.e)
    b, _ = solve_penalty(fn, penalty * q.e.sum(), np.zeros(U.shape[1]))
    pooled = U[n:].dot(b)
    intervals = interval_risks(q, U, b, [split], time_penalty)
    return dict(pooled=pooled, pairs=intervals["pairs"], case=intervals["patient"])

def landmark_keys():
    return [
        "training_estimated",
        "higher_light",
        "annual_strong_pairs",
        "reported_half",
        "gaussian_trend",
        "ordinal_paired",
        "ordinal_paired_light",
        "both_paired_light",
        "reports_main",
        "paired_noclock",
        "paired_half",
        "paired_noempirical",
    ]

def landmark_update(a, b, u, v, dm, inner, y, frame_a, frame_b, memory=None):
    """Update an already cross-fitted Cox model using only data through the landmark."""
    if not (a.index.equals(frame_a.index) and b.index.equals(frame_b.index)):
        raise ValueError("Longitudinal and clinical records have different subjects")
    if not a.index.is_unique or a.index.intersection(b.index).size:
        raise ValueError("Repeated training or overlapping patients")
    if not (frame_a.shape[1] == 96 and frame_a.columns.equals(frame_b.columns)):
        raise ValueError("Unexpected trajectory layout")
    n = len(a)
    F = np.vstack([frame_a.to_numpy(float), frame_b.to_numpy(float)]).reshape(-1, 8, 12)
    k = "strong_early" if dm == 2 else "unified"
    scale = slope_fit(u, v, inner[k])
    if scale < 1.0e-6 or np.min(np.isfinite(F[:n]).sum((0, 1))) < 50:
        return {
            key: y["course_core" if key == "paired_noclock" else "timed_course"].copy()
            for key in landmark_keys()
        }
    X = scaled(F, n)
    offset = scale * (np.r_[inner[k], y["core"]] - inner[k].mean())
    q = SimpleNamespace(n=n, t=u, e=v, offset=offset)
    x = pd.concat([a, b])
    factors = np.column_stack([x.base__grade.ge(3), x.hist__medany.eq(1), x.base__iv.eq(1)]).astype(
        float
    )
    ctx = center(factors, n)

    def cross(a):
        return center(tensor(center(a, n), ctx), n)

    A = feature(X, n, profiles(X[:n]))["late"]
    U = center(tensor(A, ctx), n)
    P, H = fit_profile(X, observations(F), n, meter=1.6)
    Z = forms(P, H, n)["late"]
    O = cross(Z)
    combo = cross(center(A + Z, n))
    # Fit an initial profile using training data alone and retain its coordinate order.
    learned = learn(X[:n], 3, 9310, steps=17)[2]
    provisional = feature(X, n, refine(X[:n], learned))["late"]
    J = center(tensor(provisional, ctx), n)
    obj = projections(X, n)
    S = obj["slopes"]
    V = cross(S)
    W = cross(S[:, 5:10])
    main = center(obj["components"][:, :3], n)

    def timed(B, pen=0.13):
        return correction_sets(q, B, penalty=pen)["pairs"]

    def joint(B):
        return np.column_stack([B, 0.65 * V, 0.65 * W])

    if memory is not None:
        memory["interaction"] = center(joint(O), n)
    adjustment = timed(joint(O), 0.065)
    base = y["timed_course"]
    values = dict(
        training_estimated=base + 0.7 * residual_cox(J, offset, u, v, penalty=0.13) / scale,
        higher_light=base + 0.7 * residual_cox(O, offset, u, v, penalty=0.065) / scale,
        annual_strong_pairs=base + 0.7 * timed(U) / scale,
        reported_half=base
        + (0.70 * timed(U) + 0.50 * residual_cox(W, offset, u, v, penalty=0.13)) / scale,
        gaussian_trend=base + 0.7 * timed(np.column_stack([U, V])) / scale,
        ordinal_paired=base + 0.7 * timed(joint(O)) / scale,
        ordinal_paired_light=base + 0.7 * adjustment / scale,
        both_paired_light=base + 0.7 * timed(joint(combo), 0.065) / scale,
        reports_main=base + 0.7 * timed(np.column_stack([combo, W, 0.4 * main])) / scale,
        paired_noclock=y["course_core"] + 0.7 * adjustment / scale,
        paired_half=base + 0.35 * adjustment / scale,
        paired_noempirical=base + 0.7 * timed(joint(J), 0.065) / scale,
    )
    assert list(values) == landmark_keys() and np.isfinite(list(values.values())).all()
    return values

def times(t, e, offset):
    days, inv = np.unique(t, return_inverse=True)
    order = np.argsort(t, kind="stable")
    begin = np.searchsorted(t[order], days)
    D = np.bincount(inv, weights=e)
    R = np.exp(offset[order])[::-1].cumsum()[::-1][begin]
    count = np.bincount(inv)[::-1].cumsum()[::-1]
    d0 = D / R
    return SimpleNamespace(
        days=days,
        inv=inv,
        order=order,
        begin=begin,
        D=D,
        R=R,
        d0=d0,
        comparable=D * (count - D),
        e=e,
        offset=offset,
    )

def gate_parameters(k, p, hidden, seed):
    if hidden == 0:
        return np.zeros(k * p)
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(p, hidden))
    V = np.zeros((hidden, k))
    return np.r_[W.ravel(), V.ravel()]

def network(X, h, k, w, offset):
    if h == 0:
        return offset + X.dot(w.reshape(-1, k)), None
    d = X.shape[1] * h
    a = np.tanh(X.dot(w[:d].reshape(-1, h)))
    return offset + a.dot(w[d:].reshape(h, k)), a

def gate_gradient(X, h, k, offset, targets, center, ridge):
    def fg(w):
        logits, H = network(X, h, k, w, offset)
        logits -= logsumexp(logits, axis=1, keepdims=True)
        residual = np.exp(logits) - targets
        if h == 0:
            gradient = X.T.dot(residual).ravel()
        else:
            d = X.shape[1] * h
            delta = residual.dot(w[d:].reshape(h, k).T) * (1.0 - H * H)
            gradient = np.r_[X.T.dot(delta).ravel(), H.T.dot(residual).ravel()]
        return -(targets * logits).sum() + 0.5 * ridge * np.sum(
            (w - center) ** 2
        ), gradient + ridge * (w - center)

    return fg

def baseline(q, resp, eta, prior):
    K = resp.shape[1]
    D = np.stack([np.bincount(q.inv, weights=q.e * z) for z in resp.T], axis=1)
    R = (resp * np.exp(eta))[q.order][::-1].cumsum(0)[::-1][q.begin]
    return (D + prior * q.D[:, None] / K) / (R + prior * q.R[:, None] / K)

def class_loglik(q, eta, D):
    # Counting-process likelihood, with tied failures at the same nonparametric increment.
    return q.e[:, None] * (eta + np.log(D[q.inv].clip(1.0e-100))) - np.exp(eta) * D.cumsum(0)[q.inv]

def penalty(d, q, prior):
    return prior * (q.D[:, None] * np.log(d.clip(1.0e-100)) - q.R[:, None] * d).sum() / d.shape[1]

def optimize_experts(X, resp, q, d, b, lam, shared):
    p, k = b.shape
    expected = d.cumsum(0)[q.inv]

    def objective(params):
        w = params.reshape(p, k)
        delta = w - w.mean(1, keepdims=True)
        eta = q.offset[:, None] + X.dot(w)
        count = np.exp(eta) * expected
        val = (resp * (count - q.e[:, None] * eta)).sum() + 0.5 * (
            lam * np.sum(w * w) + shared * np.sum(delta * delta)
        )
        grad = X.T.dot(resp * (count - q.e[:, None])) + lam * w + shared * delta
        return val, grad.ravel()

    initial = b.ravel()
    ans = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1.0e-7, ftol=1.0e-11, maxiter=45, maxls=60),
    )
    assert np.isfinite(ans.fun) and ans.fun <= objective(initial)[0] + 1.0e-7
    return ans.x.reshape(p, k)

def fit_experts(
    X,
    A,
    P,
    t,
    e,
    offset,
    lam=0.10,
    share=0.03,
    prior=0.6,
    smoothing=0.04,
    hidden=0,
    steps=9,
    learn=True,
    seed=91083,
):
    """Fit class-specific Cox partial risks with a regularized common gate."""
    assert len(X) == len(A) == len(P) == len(t) == len(e) == len(offset)
    assert np.isfinite(X).all() and np.isfinite(A).all() and (P > 0).all() and prior > 0.0
    k = P.shape[1]
    p = X.shape[1]
    base = np.log(P)
    q = times(t, e, offset)
    b = np.zeros((p, k))
    initial = gate_parameters(k, A.shape[1], hidden, seed)
    w = initial.copy()
    d = np.repeat(q.d0[:, None], k, axis=1)
    lam *= e.sum() / k
    share *= e.sum() / k
    ridge = smoothing * len(X) / max(1.0, hidden if hidden else 1.0)

    def calc(b, w, d):
        eta = offset[:, None] + X.dot(b)
        logit = network(A, hidden, k, w, base)[0]
        logit -= logsumexp(logit, axis=1, keepdims=True)
        logp = class_loglik(q, eta, d) + logit
        delta = b - b.mean(1, keepdims=True)
        value = logsumexp(logp, axis=1).sum() + penalty(d, q, prior)
        value -= 0.5 * (
            lam * (b * b).sum() + share * (delta * delta).sum() + ridge * np.sum((w - initial) ** 2)
        )
        return value, softmax(logp, axis=1)

    value, R = calc(b, w, d)
    record = [value]
    for it in range(steps):
        if learn and it > 0:
            fg = gate_gradient(A, hidden, k, base, R, initial, ridge)
            sol = minimize(
                fg,
                w,
                method="L-BFGS-B",
                jac=True,
                options=dict(ftol=1.0e-10, gtol=1.0e-6, maxiter=30, maxls=50),
            )
            assert np.isfinite(sol.fun) and sol.fun <= fg(w)[0] + 1.0e-7
            w = sol.x
        d = baseline(q, R, offset[:, None] + X.dot(b), prior)
        b = optimize_experts(X, R, q, d, b, lam, share)
        new, R = calc(b, w, d)
        assert np.isfinite(new) and new >= value - 1.0e-6, (new, value)
        record.append(new)
        if new - value < 1.0e-6:
            break
        value = new
    assert np.isfinite(d).all() and np.min(d) >= 0.0
    return SimpleNamespace(q=q, b=b, w=w, d=d, k=k, hidden=hidden, trace=record)

def predict_experts(model, X, A, P, offset, return_curve=False):
    """Use only the fitted training calendar and each patient's own record."""
    m = model
    q = m.q
    eta = offset[:, None] + X.dot(m.b)
    logit = network(A, m.hidden, m.k, m.w, np.log(P))[0]
    logit -= logsumexp(logit, axis=1, keepdims=True)
    r = np.exp(eta)
    increment = m.d[q.D > 0]
    weights = q.comparable[q.D > 0]
    base = q.d0[q.D > 0]
    cum = increment.cumsum(0) - 0.5 * increment
    b0 = base.cumsum() - 0.5 * base
    assert np.min(b0) > 0.0
    logs = -r[:, None, :] * cum[None, :, :] + logit[:, None, :]
    ls = logsumexp(logs, axis=2)
    if return_curve:
        logS = logsumexp(
            -r[:, None, :] * increment.cumsum(0)[None, :, :] + logit[:, None, :], axis=2
        )
        return np.exp(logS)
    lhr = np.log(np.maximum(-ls, 1.0e-15) / b0)
    # The marginal, time-specific intensity uses survival-weighted class probabilities.
    lh = (
        logsumexp(
            logs + eta[:, None, :] + np.log(increment[None, :, :] / base[None, :, None]), axis=2
        )
        - ls
    )
    y = dict(
        instant=np.average(lh, axis=1, weights=weights),
        cumulative=np.average(lhr, axis=1, weights=weights),
        probability=np.average(-np.exp(ls), axis=1, weights=weights),
        arithmetic=(np.exp(logit) * eta).sum(1),
    )
    assert np.isfinite(list(y.values())).all()
    return y

def expert_keys():
    return ["tiny_instant", "tiny_blend"]

def expert_update(a, b, u, v, dm, inner, y, frame_a, frame_b):
    if not (a.index.equals(frame_a.index) and b.index.equals(frame_b.index)):
        raise ValueError("Longitudinal and clinical records have different subjects")
    if not a.index.is_unique or a.index.intersection(b.index).size:
        raise ValueError("Repeated training or overlapping patients")
    n = len(u)
    assert n == len(a) == len(v)
    F = np.vstack([frame_a.to_numpy(float), frame_b.to_numpy(float)]).reshape(-1, 8, 12)
    k = "strong_early" if dm == 2 else "unified"
    scale = slope_fit(u, v, inner[k])
    if scale < 1.0e-6 or np.min(np.isfinite(F[:n]).sum((0, 1))) < 50:
        return {key: y["ordinal_paired_light"].copy() for key in expert_keys()}
    X = scaled(F, n)
    P, H = fit_profile(X, observations(F), n, meter=1.6)
    group = 0.9 * (0.5 * P[:, -1] + 0.5 * P[:, 5:].mean(1)) + 0.1 / 3.0
    state = forms(P, H, n)["late"]
    obj = projections(X, n)
    slope = center(obj["slopes"], n)
    data = pd.concat([a, b])
    factors = np.column_stack(
        [data.base__grade.ge(3), data.hist__medany.eq(1), data.base__iv.eq(1)]
    ).astype(float)
    clinical = np.column_stack(
        [
            data.base__grade.ge(3),
            data.base__sites.ge(2),
            data.base__iv.eq(1),
            data.hist__medany.eq(1),
            data.hist__PTMEDREAS1.eq(1),
            data.hist__medgap < np.log1p(365.0 / 90.0),
            data.safety__CTCCOUNT.gt(0.0),
            data.health__worst.ge(1.0),
            data.health__latest.ge(1.0),
        ]
    )
    ctx = center(factors, n)
    features = center(
        np.column_stack(
            [center(clinical, n), center(state, n), slope, center(obj["components"][:, :3], n)]
        ),
        n,
    )
    gate = np.column_stack([features, np.ones(len(data))])
    common = inner[k].mean()
    offset = scale * (inner[k] - common)
    model = fit_experts(
        ctx[:n],
        gate[:n],
        group[:n],
        u,
        v,
        offset,
        lam=0.065,
        hidden=6,
        learn=True,
        steps=8,
        seed=61951,
    )
    z = scale * (y["timed_course"] - common)
    risk = np.empty(len(b))
    for start in range(0, len(b), 256):
        window = slice(n + start, n + start + 256)
        part = slice(start, start + 256)
        risk[part] = predict_experts(model, ctx[window], gate[window], group[window], z[part])[
            "instant"
        ]
    score = y["timed_course"] + 0.65 * (risk - z) / scale
    result = dict(tiny_instant=score, tiny_blend=0.75 * y["ordinal_paired_light"] + 0.25 * score)
    assert list(result) == expert_keys() and np.isfinite(list(result.values())).all()
    return result

def kernel_keys():
    return ["joint_half", "gp_high", "joint_neural", "gp_low", "partial_gp", "gp_only"]

def integrate(memory, y):
    if "interaction" not in memory:
        return {key: y["ordinal_paired_light"].copy() for key in kernel_keys()}
    Z = memory["interaction"]
    R = memory["gram"]
    n = R.shape[1]
    M = Z[:n]
    weight = memory["multiplier"]
    fit = memory["coef"]
    # Schur complement of the existing kernel. The training sample supplies
    # all scale, fitting and whitening terms.
    assert len(R) == len(Z) and len(fit) == n
    U = solve(R[:n] + np.diag(memory["diagonal"]), M, assume_a="pos")
    precision = M.T.dot(U)
    rhs = M.T.dot(fit)
    query = Z[n:] - R[n:].dot(U)

    def change(level):
        v = solve(precision + np.eye(M.shape[1]) / level, rhs, assume_a="pos")
        return weight * query.dot(v)

    low = change(9.0)
    mid = change(18.0)
    high = change(30.0)
    base = y["timed_course"]
    joint = y["ordinal_paired_light"]
    shared = 0.5 * (base + joint)
    result = dict(
        joint_half=shared + mid,
        gp_high=shared + high,
        joint_neural=0.75 * (shared + mid) + 0.25 * y["tiny_instant"],
        gp_low=shared + low,
        partial_gp=0.70 * joint + 0.30 * base + low,
        gp_only=base + mid,
    )
    assert list(result) == kernel_keys() and np.isfinite(list(result.values())).all()
    return result

def ranked_keys():
    return ["ranked", "ranked_neural", "censored", "censored_neural", "swap_rank", "censored_high"]

def conditional_update(memory, y, u, v, dm):
    if "interaction" not in memory:
        return {key: y["ordinal_paired_light"].copy() for key in ranked_keys()}
    n = len(u)
    original = memory["gram"]
    Z = memory["interaction"]
    multiplier = memory["multiplier"]
    prior = memory["coef"]
    R = original + 18.0 * Z.dot(Z[:n].T)
    coef = solve(R[:n] + np.diag(memory["diagonal"]), memory["response"], assume_a="pos")
    difference = R[n:].dot(coef) - original[n:].dot(prior)
    uncensored = gain = difference * multiplier
    from_old = y["joint_half"] - 0.5 * (y["timed_course"] + y["ordinal_paired_light"])
    np.testing.assert_allclose(uncensored, from_old, atol=2.0e-10, rtol=0.0)
    A, B = representation(R)
    setting = (allpairs(u, v)["long" if dm == 2 else "far"], "sigmoid", 0.33, 0.75, 1.0)
    pair = fit(A, B, A.T.dot(coef), setting) - memory["rank"]
    latent = latent_observations(R, u, v, memory["lam"]) - memory["latent"]
    censored = y["joint_half"] + (0.14 * (latent - difference) if dm == 2 else 0.29 * latent)
    updated = censored + 0.25 * pair
    neural = y["tiny_instant"]
    results = dict(
        ranked=updated,
        ranked_neural=0.75 * updated + 0.25 * neural,
        censored=censored,
        censored_neural=0.75 * censored + 0.25 * neural,
        swap_rank=y["joint_half"] - 0.5 * gain + 0.25 * pair,
        censored_high=y["joint_half"] - 0.5 * gain + 0.5 * latent,
    )
    assert list(results) == ranked_keys() and np.isfinite(list(results.values())).all()
    return results

def design_v4(root, split):
    raw, x = read(root, split)
    x = intervals(root, split, extend(root, split, enhance(x)))
    assert not {ID, "STUDYTYPE", *TARGET}.intersection(x.columns)
    return raw, x

def improved(x, z, t, e, domain):
    linear = candidates(x, z, t, e, domain)["ensemble"]
    profile = ROBUST if domain == 2 else TRANSPORT
    h = dict(
        profile,
        hist=1.35,
        course=0.9,
        interval=0.3,
        density=0.5,
        time=0.6,
        ec=0.75,
        wt=0.4,
        q0=0.28,
        safety=0.2,
    )
    if domain == 2:
        h.update(mh=0.15, cm=0.05, ae=0.06)
    else:
        assert not {"mh", "cm", "ae", "process", "schedule", "specific"}.intersection(h)
    penalty = 650 * len(x) / 917
    targets = np.hstack(
        [survival_targets(np.minimum(t, day), e * (t <= day)) for day in [np.inf, 365, 1095]]
    )
    kernel = hybrid(matrices(x, z, h), weights={"tumor": 3})
    old = fitk(kernel, targets, penalty)
    ref = (0.7 * old[:, ::2] + 0.3 * old[:, 1::2]).dot([0.3, 0.25, 0.45])
    v3 = 0.35 * linear + 0.65 * 1.45 * ref
    scores = (targets - targets.mean(0)) / targets.std(0)
    y = (0.7 * scores[:, ::2] + 0.3 * scores[:, 1::2]).dot([0.2, 0.2, 0.6])
    w = follow_up_weights(t, e)
    new = kernel + history_kernel(x, z, h)
    n = len(x)
    coef = solve(
        new[:n] + np.diag(penalty * w.mean() / w), y - np.average(y, weights=w), assume_a="pos"
    )
    v4 = 0.35 * linear + 0.65 * 1.45 * new[n:].dot(coef)
    assert np.isfinite([v3, v4]).all()
    return {"v3": v3, "v4": v4}

def medication_pairs(root, split, index):
    """Make all dated pairs within each person. Ignore pairs without strict order."""
    fields = [ID, "PTMEDSET", "PTMEDSTARTDAY", "PTMEDENDDAY"]
    raw = pd.read_csv(Path(root) / split / "PriorMED.csv", dtype={ID: str}, usecols=fields)
    if not raw[ID].isin(index).all():
        raise ValueError("Unmatched medication record")
    start = raw.PTMEDSTARTDAY.to_numpy(float)
    finish = raw.PTMEDENDDAY.to_numpy(float)
    if np.any((start > 99) | (finish > 99)):
        raise ValueError("Post-landmark medication record")
    dates = np.where(np.isfinite(finish), finish, start)
    setting = raw.PTMEDSET.to_numpy(float)
    rows = []
    for key, points in raw.groupby(ID, sort=False).indices.items():
        earlier, later = np.where(dates[points, None] < dates[points])
        if len(earlier):
            rows.append(
                pd.DataFrame(
                    {
                        ID: key,
                        "first": setting[points[earlier]],
                        "second": setting[points[later]],
                        "time": np.arcsinh(dates[points[later]] / 120.0),
                    }
                )
            )
    if not rows:
        return pd.DataFrame(columns=[ID, "first", "second", "time"])
    return pd.concat(rows, ignore_index=True)

def pair_map(events, index):
    # Exclude incomplete settings only from the new ordered-pair covariance.
    events = events.dropna(subset=["first", "second"])
    pts = index.get_indexer(events[ID])
    active = pts >= 0
    pts = pts[active]
    n = len(index)
    count = np.bincount(pts, minlength=n)
    weight = 1.0 / np.maximum(1, count[pts]) ** 0.72
    projector = csr_matrix((weight, (pts, np.arange(len(pts)))), shape=(n, len(pts)))
    values = events.loc[active, ["first", "second", "time"]].to_numpy(float)
    return projector, values

def setting_kernel(fit_data, query_data, fit_index, query_index):
    """Match both settings, then compare recency. No query-to-query terms."""
    n = len(fit_index)
    L, x = pair_map(fit_data, fit_index)
    R, z = pair_map(query_data, query_index)
    if not len(x):
        return np.zeros((n + len(query_index), n))

    def apply(projector, query):
        out = np.zeros((projector.shape[0], n))
        for lo in range(0, len(query), 240):
            part = slice(lo, lo + 240)
            f = query[part]
            earlier = 0.25 + 0.75 * (f[:, 0, None] == x[None, :, 0])
            later = 0.25 + 0.75 * (f[:, 1, None] == x[None, :, 1])
            distance = (f[:, 2, None] - x[None, :, 2]) / 0.9
            gram = earlier * later * np.exp(-0.5 * distance**2)
            out += projector[:, part].dot(L.dot(gram.T).T)
        return out

    H = np.vstack([apply(L, x), apply(R, z)])
    H -= H[:n].mean(axis=0)
    H -= H.mean(axis=1, keepdims=True)
    H /= max(1.0e-6, np.diag(H).mean())
    if not np.isfinite(H).all():
        raise ValueError("Invalid history covariance")
    return H

def registry_risk(a, b, u, v, clock_a, clock_b, frame_a, frame_b, history, seed=7917011):
    """The training registry supplies every outcome, scale and fitted parameter."""
    if len(a.index.intersection(b.index)) or not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Training and query patients must be distinct")
    assert a.index.equals(clock_a.index) and b.index.equals(clock_b.index)
    m = {}
    y = research_fit(a, b, u, v, 2, memory=m)
    n = len(a)
    inner = {k: np.full(n, np.nan) for k in ("smooth135", "strong_early")}
    for i, j in KFold(4, shuffle=True, random_state=seed).split(u):
        s = research_fit(a.iloc[i], a.iloc[j], u[i], v[i], 2)
        for k in inner:
            inner[k][j] = s[k]
    assert np.isfinite(list(inner.values())).all()
    y["core"] = y["strong_early"]
    y["schedule"] = adjust(u, v, inner["smooth135"], y["smooth135"], clock_a, clock_b)
    y["cox_corrected"] = adjust(u, v, inner["strong_early"], y["core"], clock_a, clock_b)
    y.update(progression_fit(a, b, u, v, inner, y, 2))
    y.update(landmark_update(a, b, u, v, 2, inner, y, frame_a, frame_b, memory=m))
    if "interaction" not in m:
        raise ValueError("Insufficient longitudinal information for the validated model")

    # The original ranking and censored-time corrections use the original covariance.
    W = m["interaction"]
    K = m["gram"] + 18.0 * W.dot(W[:n].T)
    noise = np.diag(m["diagonal"])
    alpha = solve(K[:n] + noise, m["response"], assume_a="pos")
    baseline = K[n:].dot(alpha)
    change = baseline - m["gram"][n:].dot(m["coef"])
    A, B = representation(K)
    direct = fit(A, B, A.T.dot(alpha), (allpairs(u, v)["long"], "sigmoid", 0.33, 0.75, 1.0))
    latent = latent_observations(K, u, v, m["lam"]) - m["latent"]
    shared = 0.5 * (y["timed_course"] + y["ordinal_paired_light"])
    ranked = (
        shared + m["multiplier"] * change + 0.14 * (latent - change) + 0.25 * (direct - m["rank"])
    )
    # Change just the regularized regression term by adding the history covariance.
    assert history.shape == K.shape
    expanded = K + 48.0 * history
    beta = solve(expanded[:n] + noise, m["response"], assume_a="pos")
    risk = ranked + m["multiplier"] * (expanded[n:].dot(beta) - baseline)
    if not np.isfinite(risk).all():
        raise ValueError("Invalid registry risk")
    return risk

def legacy_pair_map(events, index):
    pts = index.get_indexer(events[ID])
    active = pts >= 0
    pts = pts[active]
    n = len(index)
    count = np.bincount(pts, minlength=n)
    weight = 1.0 / np.maximum(1, count[pts]) ** 0.72
    projector = csr_matrix((weight, (pts, np.arange(len(pts)))), shape=(n, len(pts)))
    values = events.loc[active, ["first", "second", "time"]].to_numpy(float)
    return projector, values

def legacy_setting_kernel(fit_data, query_data, fit_index, query_index):
    """Match both settings, then compare recency. No query-to-query terms."""
    n = len(fit_index)
    L, x = legacy_pair_map(fit_data, fit_index)
    R, z = legacy_pair_map(query_data, query_index)
    if not len(x):
        return np.zeros((n + len(query_index), n))

    def apply(projector, query):
        out = np.zeros((projector.shape[0], n))
        for lo in range(0, len(query), 240):
            part = slice(lo, lo + 240)
            f = query[part]
            earlier = 0.25 + 0.75 * (f[:, 0, None] == x[None, :, 0])
            later = 0.25 + 0.75 * (f[:, 1, None] == x[None, :, 1])
            distance = (f[:, 2, None] - x[None, :, 2]) / 0.9
            gram = earlier * later * np.exp(-0.5 * distance**2)
            out += projector[:, part].dot(L.dot(gram.T).T)
        return out

    H = np.vstack([apply(L, x), apply(R, z)])
    H -= H[:n].mean(axis=0)
    H -= H.mean(axis=1, keepdims=True)
    H /= max(1.0e-6, np.diag(H).mean())
    if not np.isfinite(H).all():
        raise ValueError("Invalid history covariance")
    return H

def case_features(x):
    v = lambda name: x["base__" + name]
    fields = [
        v("AGEGROUP").le(2),
        v("AGEGROUP").ge(4),
        v("MENOSTAT").eq(1),
        v("grade").ge(3),
        v("iv").eq(1),
        v("sites").ge(2),
        v("THERAPY1").eq(1),
        v("THERAPY2").eq(1),
        x.hist__medany.eq(1),
        x.hist__medgap.lt(np.log1p(365 / 90)),
        x.hist__PTMEDREAS1.eq(1),
        x.health__worst.ge(1),
        x.health__latest.ge(2),
        x.health__worst.isna(),
        x.health__weight_loss.ge(3),
        x.health__weight_change.isna(),
        x.safety__CTCCOUNT.gt(0),
        x.safety__SAECOUNT.gt(0),
        x.process__VSvisits.ge(np.log1p(4)),
        x.process__ECOGvisits.ge(np.log1p(4)),
        x.process__QS1visits.ge(np.log1p(2)),
        x.process__ECOGlast.ge(80),
    ]
    return np.column_stack(fields).astype(float)

def zscore(F, n, with_missing=True):
    assert not np.isinf(F).any()
    H = np.array(F, dtype=float, copy=True)
    mask = np.isnan(H)
    if with_missing:
        H = np.column_stack([H, mask.astype(float)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nan_to_num(np.nanmean(H[:n], axis=0))
        sd = np.nan_to_num(np.nanstd(H[:n], axis=0))
    keep = (sd > 1.0e-7) & (np.isfinite(H[:n]).sum(0) >= 12)
    W = ((H[:, keep] - mean[keep]) / sd[keep]).clip(-3.0, 3.0)
    W = np.nan_to_num(W, nan=0.0)
    W -= W[:n].mean(0)
    W /= np.sqrt(np.mean(np.sum(W[:n] ** 2, axis=1))).clip(1.0e-8)
    assert np.isfinite(W).all()
    return W

BLOCKS = ("MH", "CM", "CTC", "SAE")

def train_unit(X, n):
    Z = X - X[:n].mean(0)
    return Z / max(0.01, np.sqrt((Z[:n] ** 2).sum() / n))

def reduce(F, n):
    A = F[:n]
    keep = ((A > 0).sum(0) >= 8) & (A.std(0) > 1.0e-6)
    # Omitting all patients with adverse events leaves the CTC family unsupported.
    # A zero column contributes no signal and cannot use codes observed only in a held-out subset.
    if not keep.any():
        return np.zeros((len(F), 1), dtype=float)
    Y = F[:, keep].copy()
    # Partial variance normalization downweights rare isolated codes.
    return train_unit(Y / np.sqrt(Y[:n].std(0) + 0.16), n)

def loo(X, Y, n, check=False):
    """Residual with each fitting person's own response vector withheld.
    Centering and basis are defined on X and Y in the fitting sample only.
    The intercept is unpenalized. The fixed-design LOO identity is checked directly.
    """
    W = np.c_[np.ones(len(X)), X]
    diag = np.diag(np.r_[0.0, np.full(X.shape[1], 0.12 * n)])
    H = W[:n].T.dot(W[:n]) + diag
    A = cho_solve(cho_factor(H), W[:n].T)
    C = A.dot(Y[:n])
    leverage = np.sum(W[:n] * A.T, axis=1)
    assert np.min(leverage) > 0.0 and np.max(leverage) < 0.98
    out = Y - W.dot(C)
    out[:n] /= 1.0 - leverage[:, None]
    if check:
        for i in [3, n // 2, n - 2]:
            ok = np.arange(n) != i
            B = W[:n][ok]
            D = Y[:n][ok]
            full = cho_solve(cho_factor(B.T.dot(B) + diag), B.T.dot(D))
            held = Y[i] - W[i : i + 1].dot(full)[0]
            np.testing.assert_allclose(held, out[i], rtol=0.0, atol=1.0e-9)
    return out

def feature_blocks(F, i, j, check=False):
    n = len(i)
    order = np.r_[i, j]
    A = {k: reduce(F[k][order], n) for k in BLOCKS}
    context = zscore(F["context"][order], n)
    U = {}
    q = []
    for k in BLOCKS:
        B = np.column_stack([context, *[v for z, v in A.items() if z != k]]) / 2.0
        u = loo(B, A[k], n, check)
        U[k] = train_unit(u, n)
        q.extend(
            [
                np.linalg.norm(u, axis=1),
                np.sum(np.abs(u), axis=1),
                np.max(np.abs(u), axis=1),
                np.sum(u, axis=1),
                np.sum(u * A[k], axis=1),
                np.linalg.norm(A[k], axis=1),
            ]
        )
    return dict(
        raw=train_unit(np.column_stack(list(A.values())), n),
        residual=train_unit(np.column_stack(list(U.values())), n),
        medications=U["CM"],
        events=train_unit(np.column_stack([U["CTC"], U["SAE"]]), n),
        magnitude=zscore(np.column_stack(q), n),
    )

rc = SimpleNamespace(
    ID=ID,
    TARGET=TARGET,
    adjust=adjust,
    conditional_update=conditional_update,
    enrich=enrich,
    expert_update=expert_update,
    integrate=integrate,
    landmark_update=landmark_update,
    progression_fit=progression_fit,
    research_fit=research_fit,
    slope_fit=slope_fit,
    state_frame=state_frame,
    timing=timing,
)

cp = SimpleNamespace(
    design_v4=design_v4,
    improved=improved,
    medication_pairs=medication_pairs,
    registry_risk=registry_risk,
    setting_kernel=setting_kernel,
)

ap = SimpleNamespace(setting_kernel=legacy_setting_kernel)

BASE = ("v4", "v7", "tiny_blend", "ranked", "setting", "complete")

PORTABLE = BASE + ("medication",)

FULL = PORTABLE + ("standalone", "updated")

def augmented_predictions(a, b, t, e, ca, cb, sa, sb, history, seed, trace=None):
    """One fit produces six rankings without using any query outcomes."""
    assert all(x.index.equals(a.index) for x in [ca, sa])
    assert all(x.index.equals(b.index) for x in [cb, sb])
    assert not len(a.index.intersection(b.index))
    n = len(a)
    m = {}
    y = rc.research_fit(a, b, t, e, 2, include_reference=True, memory=m)
    inner = {k: np.full(n, np.nan) for k in ("smooth135", "strong_early")}
    for u, v in KFold(4, shuffle=True, random_state=seed).split(t):
        preds = rc.research_fit(a.iloc[u], a.iloc[v], t[u], e[u], 2)
        for k in inner:
            inner[k][v] = preds[k]
    assert np.isfinite(list(inner.values())).all()
    y["core"] = y["strong_early"].copy()
    y["schedule"] = rc.adjust(t, e, inner["smooth135"], y["smooth135"], ca, cb)
    y["cox_corrected"] = rc.adjust(t, e, inner["strong_early"], y["core"], ca, cb)
    y.update(rc.progression_fit(a, b, t, e, inner, y, 2))
    y.update(rc.landmark_update(a, b, t, e, 2, inner, y, sa, sb, memory=m))
    y.update(rc.expert_update(a, b, t, e, 2, inner, y, sa, sb))
    y.update(rc.integrate(m, y))
    y.update(rc.conditional_update(m, y, t, e, 2))
    W = m["interaction"]
    K = m["gram"] + 18.0 * W.dot(W[:n].T)
    noise = np.diag(m["diagonal"])
    offset = K[n:].dot(solve(K[:n] + noise, m["response"], assume_a="pos"))
    for tag, H in history.items():
        assert H.shape == (len(a) + len(b), len(a))
        G = K + 48.0 * H
        effect = G[n:].dot(solve(G[:n] + noise, m["response"], assume_a="pos"))
        y[tag] = y["ranked"] + m["multiplier"] * (effect - offset)
        if trace is not None and tag == "complete":
            trace.update(gram=G, noise=noise, response=m["response"], baseline=effect, multiplier=m["multiplier"])
    result = {k: y[k] for k in BASE}
    assert np.isfinite(list(result.values())).all()
    return result

def expert_fit(x, clk, fr, ev, i, j, t, e, seed=7917011, complete_only=False, trace=None):
    """t and e are the fitting vectors only. All other inputs contain only day 99 attributes."""
    assert (
        len(i) == len(t) == len(e)
        and len(i) > 0
        and len(j) > 0
        and len(np.unique(np.r_[i, j])) == len(i) + len(j)
    )
    assert x.index.is_unique and x.index.equals(clk.index) and x.index.equals(fr.index)
    assert not set(rc.TARGET + [rc.ID]) & set(x.columns)
    assert np.isfinite(t).all() and (t > 99).all() and np.isin(e, [0.0, 1.0]).all()
    fit = x.index[i]
    query = x.index[j]
    K = cp.setting_kernel(ev, ev, fit, query)
    params = (x.iloc[i], x.iloc[j], t, e, clk.iloc[i], clk.iloc[j], fr.iloc[i], fr.iloc[j])
    if complete_only:
        return {"complete": cp.registry_risk(*params, K, seed)}
    L = ap.setting_kernel(ev, ev, fit, query)
    if trace is not None:
        trace.update(i=i, j=j)
    return augmented_predictions(*params, {"complete": K, "setting": L}, seed, trace)

def medication_expert(X, f, t, e, inner, query):
    """Half-strength, same-fold pair correction on training-residualized medication counts."""
    n = len(t)
    assert len(X) == len(t) + len(query)
    scale = rc.slope_fit(t, e, inner)
    assert scale > 0.01
    off = (inner - inner.mean()) * scale
    a, b = np.where(
        (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0))) & (f[:, None] == f)
    )
    margin = off[a] - off[b]
    weights = np.exp(-0.5 * (margin / 0.6) ** 2)
    weights /= weights.sum()

    def objective(beta):
        z = off + np.einsum("ip,p->i", X[:n], beta)
        gap = z[a] - z[b]
        value = np.sum(weights * np.logaddexp(0.0, -gap)) + 0.5 * 0.045 * beta.dot(beta)
        w = weights * expit(-gap)
        grad = np.bincount(b, w, minlength=n) - np.bincount(a, w, minlength=n)
        return value, np.einsum("ip,i->p", X[:n], grad) + 0.045 * beta

    ans = minimize(
        objective,
        np.zeros(X.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=120, maxls=40, gtol=1.0e-7, ftol=1.0e-13),
    )
    assert ans.success and np.max(np.abs(ans.jac)) < 2.0e-6
    return query + 0.5 * np.einsum("ip,p->i", X[n:], ans.x) / scale

META_NAMES = ("equal", "fixed", "cox", "pair", "bayes_weights", "gate", "signed")

def odds_objective(t, e, f):
    """Negative Cox partial log likelihood per event, Breslow for ties."""
    strata = []
    for group in np.unique(f):
        j = np.flatnonzero(f == group)
        u = j[np.argsort(-t[j], kind="stable")]
        last = np.searchsorted(-t[u], -t[u], side="right") - 1
        counts = np.bincount(last, weights=e[u], minlength=len(u))
        strata.append((u, counts))

    def fun(r):
        total = -np.sum(r * e)
        g = -e.astype(float).copy()
        for u, counts in strata:
            h = r[u]
            m = h.max()
            risk = np.exp(h - m)
            Z = np.cumsum(risk)
            total += np.sum(counts * (np.log(Z) + m))
            g[u] += risk * np.cumsum((counts / Z)[::-1])[::-1]
        return total / e.sum(), g / e.sum()

    return fun, strata

def rescale_scores(X, objective):
    center = X.mean(0)

    def calibrate(r):
        sd = r.std()
        if sd < 1.0e-9:
            raise ValueError("Constant prediction used for calibration")

        def gradient(a):
            return float(np.sum(r * objective(r * a)[1]))

        if gradient(0.0) >= 0.0:
            return 0.0
        if gradient(5.0 / sd) < 0.0:
            return 5.0 / sd
        return brentq(gradient, 0.0, 5.0 / sd, xtol=1.0e-11)

    slope = np.array([calibrate(v) for v in (X - center).T])
    assert np.isfinite(slope).all() and (slope > 0.0).any()
    return center, slope

def finite_difference(fn, init):
    rng = np.random.default_rng(90072)
    x = init + rng.normal(size=init.shape) * 0.03
    z = rng.normal(size=init.shape) * 1.0e-5
    delta = 0.5 * (fn(x + z)[0] - fn(x - z)[0])
    g = np.sum(fn(x)[1] * z)
    np.testing.assert_allclose(delta, g, rtol=1.0e-4, atol=5.0e-10)

def count_inputs(raw, x):
    """Only patient-local, day 99 attributes enter this representation."""
    assert raw.index.equals(x.index) and not set(rc.TARGET + [rc.ID]) & set(raw.columns)
    assert not raw.STAGEINITDAY.gt(99).any()
    site = raw[["METALOC" + str(k) for k in range(1, 7)]].to_numpy(float)
    clinical = np.column_stack(
        [
            case_features(x),
            site,
            *[raw.STAGEINIT.eq(i) for i in range(1, 9)],
            *[raw.HISTGRAD.eq(i) for i in range(1, 5)],
            *[raw.AGEGROUP.eq(i) for i in range(1, 3)],
        ]
    )
    assert clinical.shape[1] == 42
    D = {"context": clinical}
    for group in BLOCKS:
        frame = raw.filter(regex="^" + group + ".*_[0-9]+$")
        R = frame.fillna(0.0).to_numpy(float)
        assert np.isfinite(R).all() and (R >= 0).all() and R.shape[1] >= 20
        D[group] = np.column_stack(
            [
                np.sqrt(R),
                np.sqrt(raw[group + "COUNT"].fillna(0.0).to_numpy(float)),
                frame.isna().all(axis=1).to_numpy(float),
            ]
        )
    D["main"] = x.filter(
        regex="^(base__|health__|safety__|hist__|vital__|process__.*(visits|last)$)"
    ).to_numpy(float)
    D["wide"] = np.sqrt(raw.filter(regex="^(MH|CM|CTC|SAE).+_[0-9]+$").fillna(0.0).to_numpy(float))
    return D

def registry_tiers(
    x, clk, fr, ev, F, i, j, t, e, groups, seed=7917011, posterior_fit=None, check=False
):
    """Hold out entire patients at every step. Only fitting labels are supplied."""
    assert len(groups) == 4 and len(t) == len(e) == len(i)
    assert np.array_equal(np.sort(np.concatenate(groups)), np.sort(i))
    assert len(np.unique(np.r_[i, j])) == len(i) + len(j)
    assert x.index.is_unique and not set(rc.TARGET + [rc.ID]) & set(x.columns)
    assert np.all(t > 99.0) and len(np.unique(e)) == 2 and np.isfinite(t).all()
    lookup = np.full(len(x), -1, dtype=int)
    lookup[i] = np.arange(len(i))
    assigned = np.full(len(i), -1, dtype=int)
    for k, g in enumerate(groups):
        assigned[lookup[g]] = k
    assert (assigned >= 0).all()
    cols = PORTABLE if posterior_fit is None else FULL
    # The corrections need predictions on each inner training set. Fit on two parts,
    # score the two unseen parts together and reuse that model in the reverse direction.
    lower = {}
    for h, k in combinations(range(4), 2):
        a = np.flatnonzero((assigned != h) & (assigned != k))
        b = np.r_[groups[h], groups[k]]
        p = expert_fit(x, clk, fr, ev, i[a], b, t[a], e[a], complete_only=True)["complete"]
        assert np.isfinite(p).all()
        lower[(h, k)] = p[len(groups[h]) :]
        lower[(k, h)] = p[: len(groups[h])]

    def finish(u, q, fold, oo, score, number):
        P = feature_blocks(F, i[u], q)["medications"]
        add = medication_expert(P, fold, t[u], e[u], oo, score["complete"])
        score["medication"] = add
        if posterior_fit is not None:
            extra = posterior_fit(F, i[u], q, t[u], e[u], fold, oo, score["complete"], number)
            assert set(extra) == set(FULL) - set(PORTABLE)
            score.update(extra)
        assert set(score) == set(cols) and np.isfinite(list(score.values())).all()

    traces = [{} for _ in range(5)]
    inner = {k: np.full(len(i), np.nan) for k in cols}
    for h, test in enumerate(groups):
        u = np.flatnonzero(assigned != h)
        v = lookup[test]
        assert not len(np.intersect1d(u, v)) and len(u) + len(v) == len(i)
        oo = np.full(len(i), np.nan)
        for k in range(4):
            if k != h:
                oo[lookup[groups[k]]] = lower[(h, k)]
        f = np.unique(assigned[u], return_inverse=True)[1]
        assert np.isfinite(oo[u]).all() and np.isnan(oo[v]).all() and len(np.unique(f)) == 3
        score = expert_fit(x, clk, fr, ev, i[u], test, t[u], e[u], trace=traces[h])
        finish(u, test, f, oo[u], score, h)
        for k in cols:
            inner[k][v] = score[k]
    assert np.isfinite(list(inner.values())).all()
    query = expert_fit(x, clk, fr, ev, i, j, t, e, seed, trace=traces[4])
    # The archived outer correction used its own four-fold seed schedule.
    # Preserve it even if the stack uses a different set of four validation parts.
    old_score = np.full(len(i), np.nan)
    old_fold = np.full(len(i), -1)
    for k, (u, v) in enumerate(KFold(4, shuffle=True, random_state=seed).split(i)):
        part = expert_fit(
            x, clk, fr, ev, i[u], i[v], t[u], e[u], 1113331 + seed + 107 * k, complete_only=True
        )
        old_score[v] = part["complete"]
        old_fold[v] = k
    assert np.isfinite(old_score).all() and (old_fold >= 0).all()
    finish(np.arange(len(i)), j, old_fold, old_score, query, 4)
    return dict(models=query, inner=inner, fold=assigned, traces=traces, lower=lower)

def fit_stack_root(root, method, posterior_fit=None):
    """One risk per row, matched to the official submission template."""
    if method not in META_NAMES + ("reliable", "profile"):
        raise ValueError("Unknown stacking method")
    d, x4 = cp.design_v4(root, "train")
    test, z4 = cp.design_v4(root, "test")
    assert d.STUDYTYPE.eq(2).all() and test.STUDYTYPE.isin([1, 2]).all()
    assert x4.index.is_unique and z4.index.is_unique and not len(x4.index.intersection(z4.index))
    assert set(x4.columns) == set(z4.columns)
    z4 = z4[x4.columns]
    t, e = d[rc.TARGET].to_numpy(float).T
    pred = pd.Series(np.nan, index=z4.index, dtype=float)
    trial = test.index[test.STUDYTYPE == 1]
    result = None
    if len(trial):
        pred.loc[trial] = cp.improved(x4, z4.loc[trial], t, e, 1)["v4"]
    reg = test.index[test.STUDYTYPE == 2]
    if len(reg):
        train, x = rc.enrich(root, "train")
        query, z = rc.enrich(root, "test")
        assert train.index.equals(d.index) and query.index.equals(test.index)
        assert set(x) == set(z)
        joint = pd.concat([x, z.loc[reg, x.columns]], axis=0)
        clean = train.drop(columns=rc.TARGET + ["STUDYTYPE"])
        aligned = pd.concat([clean, query.loc[reg, clean.columns]], axis=0)
        F = count_inputs(aligned, joint)

        def merged(fun):
            A = fun(root, "train", x.index)
            B = fun(root, "test", z.index)
            return pd.concat([A, B.loc[reg, A.columns]])

        clk = merged(rc.timing)
        fr = merged(rc.state_frame)
        events = cp.medication_pairs(root, "train", x.index)
        new_events = cp.medication_pairs(root, "test", z.index)
        if new_events.empty:
            ev = events
        elif events.empty:
            ev = new_events
        else:
            ev = pd.concat([events, new_events], ignore_index=True)
        i = np.arange(len(t))
        j = np.arange(len(t), len(joint))
        groups = [i[v] for u, v in KFold(4, shuffle=True, random_state=7917011).split(i)]
        result = registry_tiers(
            joint, clk, fr, ev, F, i, j, t, e, groups, posterior_fit=posterior_fit
        )
        pred.loc[reg] = result["models"]["complete"]
    template = pd.read_csv(Path(root) / "sample_submission.csv", dtype={rc.ID: str})
    if (
        list(template) != [rc.ID, "prediction"]
        or not template[rc.ID].is_unique
        or set(template[rc.ID]) != set(pred.index)
    ):
        raise ValueError("Template does not match test records")
    template["prediction"] = template[rc.ID].map(pred)
    assert np.isfinite(template.prediction).all()
    return template, result

from pathlib import Path

import numpy as np

import pandas as pd

ps = SimpleNamespace(ID=ID, TARGET=TARGET)

VISIT = {"ECOG": "ECOGDAY", "VS": "VSTESTDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}

PRIOR = ["PriorMED", "PriorRAD", "PriorSUR"]

def early_tables(root, split):
    """Select predictors before any preprocessing, preserving missing and pruned observations."""
    root = Path(root)
    raw = pd.read_csv(root / (split + ".csv"), dtype={ps.ID: str}).set_index(ps.ID)
    data = raw.drop(columns=ps.TARGET + ["STUDYTYPE"], errors="ignore").astype(float)
    if not raw.index.is_unique or raw.index.hasnans:
        raise ValueError("Missing or duplicated patient key")
    source = {"Main": data}
    for name in list(VISIT) + PRIOR:
        z = pd.read_csv(root / split / (name + ".csv"), dtype={ps.ID: str}).set_index(ps.ID)
        if not z.index.isin(data.index).all():
            raise ValueError("Unlinked longitudinal record")
        source[name] = z.astype(float)
    for name, frame in source.items():
        if set(frame.columns) & set(ps.TARGET + [ps.ID, "STUDYTYPE"]):
            raise ValueError("Outcome in predictor table")
        if frame.filter(regex="DAY$").gt(99.0).any().any():
            raise ValueError("Future observation in " + name)
        if np.isinf(frame.to_numpy(float)).any():
            raise ValueError("Nonfinite input")
    return source

def group_concentration(d):
    """Differences between total counts and surviving detail remain aggregate information."""
    S = {}
    for prefix, total in [
        ("SAESOC", "SAE"),
        ("SAEHLG", "SAE"),
        ("CTCSOC", "CTC"),
        ("CTCHLG", "CTC"),
        ("MHSOC", "MH"),
        ("MHHLG", "MH"),
        ("CMATC", "CM"),
    ]:
        m = d.filter(regex="^" + prefix + "_[0-9]+$")
        R = m.fillna(0.0).to_numpy(float)
        assert R.shape[1] >= 10 and R.min() >= 0.0
        count = d[total + "COUNT"].fillna(0.0).to_numpy()
        used = R.sum(1)
        prob = R / np.maximum(1.0, used[:, None])
        diversity = np.sum(prob**2, axis=1)
        entropy = -np.sum(prob * np.log(np.maximum(1.0e-12, prob)), axis=1)
        spec = {
            "covered": used,
            "not_detailed": count - used,
            "fraction": used / np.maximum(1.0, count),
            "variety": (R > 0).sum(1),
            "repeated": (R >= 2).sum(1),
            "max": R.max(1),
            "top_share": prob.max(1),
            "effective": np.where(used > 0, np.exp(entropy), 0.0),
            "concentration": diversity,
        }
        S.update({"count_" + prefix + "_" + k: v for k, v in spec.items()})
    for left, right in [("CM", "MH"), ("CTC", "MH"), ("SAE", "CTC"), ("CM", "CTC")]:
        x = d[left + "COUNT"]
        y = d[right + "COUNT"]
        S["count_" + left + "_" + right + "_ratio"] = np.log1p(x) - np.log1p(y)
        S["count_" + left + "_" + right + "_joint"] = np.sqrt(x * y)
    S["count_action_ctc"] = d.AEACNRIB.notna().astype(float) * np.log1p(d.CTCCOUNT)
    S["count_mh_breadth"] = S["count_MHHLG_variety"] / (1.0 + S["count_MHSOC_variety"])
    S["count_ctc_breadth"] = S["count_CTCHLG_variety"] / (1.0 + S["count_CTCSOC_variety"])
    return pd.DataFrame(S, index=d.index)

def time_intervals(a, b):
    """Only finite, consistently ordered dates define an observed course."""
    valid = np.isfinite(a) & np.isfinite(b) & (a <= b)
    pairs = np.column_stack([a[valid], b[valid]])
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))], valid

def covered(intervals, left, right):
    border = left
    days = 0.0
    for start, stop in intervals:
        if start > right:
            break
        end = min(float(stop), right)
        days += max(0.0, end - max(border, float(start)))
        border = max(border, end)
    return days

def treatment_path(source):
    d = source["Main"]
    n = len(d)
    m = source["PriorMED"]
    r = source["PriorRAD"]
    s = source["PriorSUR"]

    def blocks(frame, columns):
        data = frame[columns].fillna(np.nan).to_numpy(float)
        return {k: data[ix] for k, ix in frame.groupby(level=0, sort=False).indices.items()}

    meds = blocks(
        m, ["PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDREAS", "PTMEDBRESP", "PTMEDNAM"]
    )
    radiate = blocks(r, ["RADIOSTARTDAY", "RADIOENDDAY"])
    surgery = blocks(s, ["SURGERYDAY"])
    empty_m = np.empty((0, 6))
    empty_r = np.empty((0, 2))
    empty_s = np.empty((0, 1))
    out = []
    for h, key in enumerate(d.index):
        rows = meds.get(key, empty_m)
        rad = radiate.get(key, empty_r)
        sur = surgery.get(key, empty_s).ravel()
        sur = sur[np.isfinite(sur)]
        path, known = time_intervals(rows[:, 0], rows[:, 1])
        rr, _ = time_intervals(rad[:, 0], rad[:, 1])
        a, b, setting, reason, response, drug = rows[known].T
        dur = b - a
        start = d.STAGEINITDAY.iloc[h]
        first = a.min() if len(a) else np.nan
        last = b.max() if len(b) else np.nan
        lastset = b == last
        num = np.isfinite(reason).sum()
        features = {
            "valid": len(a),
            "missing_span": np.isnan(rows[:, :2]).any(1).sum(),
            "prior_coverage": covered(path, -np.inf, 0.0) if len(a) else 0.0,
            "span": last - first,
            "recent_gap": -last,
            "initial_to_first": first - start,
            "initial_to_last": last - start,
            "med_and_radio": int(len(a) > 0 and len(rr) > 0),
            "med_and_surgery": int(len(a) > 0 and len(sur) > 0),
            "surgery_gap": last - sur.max() if len(sur) else np.nan,
            "radio_gap": last - rr[:, 1].max() if len(rr) else np.nan,
            "reason_n": num,
            "progress_prev": (reason == 1).sum(),
            "other_prev": (reason == 2).sum(),
            "progress_rate": ((reason == 1).sum() + 0.5) / (num + 1.0),
            "progress_head": np.sum((reason == 1) & lastset),
            "prog_recent": np.sum((reason == 1) & (b >= -365)),
            "prog_short": np.sum((reason == 1) & (dur < 180)),
            "prior_response": np.sum((response == 1) | (response == 2)),
            "prior_stable": np.sum(response == 3),
            "prior_poor": np.sum(response == 4),
            "distinct_drugs": len(np.unique(drug[np.isfinite(drug)])),
            "distinct_settings": len(np.unique(setting[np.isfinite(setting)])),
        }
        for width in [180, 730, 1825]:
            features["on_" + str(width)] = covered(path, -width, 0.0) / width
            features["off_" + str(width)] = np.clip((-last) / width, 0.0, 1.0)
        for code in (1, 2, 3):
            use = setting == code
            features["duration_" + str(code)] = dur[use].sum()
            features["last_setting_" + str(code)] = np.sum(use & lastset)
            features["since_" + str(code)] = -b[use].max() if np.any(use) else np.nan
        features["coverage_ratio"] = (
            features["prior_coverage"] / max(1.0, last - first) if len(a) else np.nan
        )
        features["days_after_start"] = covered(path, 0.0, 99.0)
        features["radio_days"] = covered(rr, -1825.0, 0.0)
        features["distinct_28d_starts"] = len(np.unique(np.floor(a / 28.0)))
        features["redundancy"] = dur.sum() - covered(path, -np.inf, np.inf)
        features["last_duration"] = dur[lastset].mean() if len(a) else np.nan
        features["duration_avg"] = dur.mean() if len(a) else np.nan
        features["duration_max"] = dur.max() if len(a) else np.nan
        features["duration_sd"] = dur.std() if len(a) > 1 else np.nan
        # Compare distinct end times. Ties are never broken by row position.
        prior, next_ = np.where(b[:, None] < b)
        gap = a[next_] - b[prior]
        features["pair_count"] = len(gap)
        features["overlap"] = np.sum(gap < 0.0)
        features["restarted_60"] = np.sum((gap >= 0.0) & (gap <= 60.0))
        features["reason_repeat"] = np.sum((reason[prior] == 1) & (reason[next_] == 1))
        features["same_drug"] = np.sum(drug[prior] == drug[next_])
        features["same_setting"] = np.sum(setting[prior] == setting[next_])
        features["switch_setting"] = np.sum(
            (setting[prior] != setting[next_]) & np.isfinite(setting[prior] + setting[next_])
        )
        features["after_progression"] = np.sum((reason[prior] == 1) & (gap >= 0.0))
        features["median_gap"] = np.median(gap) if len(gap) else np.nan
        features["duration_delta"] = np.mean(dur[next_] - dur[prior]) if len(gap) else np.nan
        out.append(features)
    z = pd.DataFrame(out, index=d.index).add_prefix("path_")
    z["path_metastatic_by_gap"] = np.log1p((-z.path_recent_gap).abs()) * d.filter(
        regex="^METALOC"
    ).sum(axis=1)
    z["path_ever_short_recent"] = z.path_prog_short.gt(0.0).astype(float) * z.path_on_180
    assert len(z) == n and np.isfinite(z.fillna(0.0).to_numpy()).all()
    return z

def longitudinal_change(source):
    d = source["Main"]
    n = len(d)
    f = {}
    frames = {}
    for table, day in VISIT.items():
        w = source[table].copy()
        w.index.name = ps.ID
        w = w.reset_index()
        md = w.groupby([ps.ID, day], sort=True).mean(numeric_only=True)
        frames[table] = md
        nraw = w.groupby(ps.ID).size().reindex(d.index, fill_value=0)
        nuniq = md.groupby(level=0).size().reindex(d.index, fill_value=0)
        f["repeat_" + table] = nraw - nuniq

    # Ties on the same recorded day have no within-day order.
    def wide(table, col):
        w = frames[table][col].unstack(level=1)
        return w.reindex(d.index)

    stamps = {}
    # Relative times are values only. Features have fixed columns even when no date is observed.
    for table in VISIT:
        series = frames[table].reset_index().groupby(ps.ID)[VISIT[table]]
        dates = {key: np.sort(v.to_numpy(float)) for key, v in series}
        stamps[table] = [dates.get(k, np.array([], float)) for k in d.index]
        for tag, lo, hi in [
            ("pre", -365, 0),
            ("first", 0, 29),
            ("second", 29, 57),
            ("third", 57, 85),
            ("late", 85, 100),
        ]:
            f[table + "_n_" + tag] = [
                int(np.count_nonzero((v >= lo) & (v < hi))) for v in stamps[table]
            ]
        if table in ("VS", "ECOG", "ECG"):
            gaps = [np.diff(v) for v in stamps[table]]
            f[table + "_longest_gap"] = [g.max() if len(g) else np.nan for g in gaps]
            f[table + "_gap_mad"] = [
                np.median(np.abs(g - np.median(g))) if len(g) > 1 else np.nan for g in gaps
            ]
            f[table + "_phase_deviation"] = [
                np.mean(np.abs(v - 14.0 * np.round(v / 14.0))) if len(v) else np.nan
                for v in stamps[table]
            ]
            f[table + "_overdue"] = [
                (99.0 - v[-1]) / (7.0 + np.median(g)) if len(g) else np.nan
                for v, g in zip(stamps[table], gaps)
            ]
    for a, b in [("VS", "ECOG"), ("VS", "ECG"), ("VS", "QS1"), ("QS1", "QS2"), ("ECOG", "QS2")]:
        both = [(x, y) for x, y in zip(stamps[a], stamps[b])]
        label = a + "_" + b
        f[label + "_same_day"] = [len(np.intersect1d(x, y)) for x, y in both]
        f[label + "_distance"] = [
            abs(x[-1] - y[-1]) if len(x) and len(y) else np.nan for x, y in both
        ]
        f[label + "_coincident"] = [
            len(np.intersect1d(x, y)) / max(1, len(np.union1d(x, y))) for x, y in both
        ]
    for name in ["latest", "late"]:

        def select(v):
            return v if name == "latest" else v[v >= 57.0]

        f[name + "_unique_days"] = [
            len(np.unique(np.concatenate([select(v[k]) for v in stamps.values()])))
            for k in range(n)
        ]
    spec = {
        "VS": ["HRTRATE", "WEIGHT", "SYSBP", "DIABP"],
        "ECOG": ["ECOG"],
        "ECG": ["QTCFTIME", "QTINTERV", "EGHEARTRAT"],
        "QS1": ["SCORE1", "SCORE2", "SCORE3"],
        "QS2": ["SCORE4", "SCORE5"],
    }
    for table, cols in spec.items():
        for col in cols:
            w = wide(table, col)
            days = w.columns.to_numpy(float)
            U = w.to_numpy(float)
            if not len(days):
                days = np.array([0.0])
                U = np.full((n, 1), np.nan)
            observed = np.isfinite(U)
            count = observed.sum(1)
            rows = np.arange(n)
            beg = observed.argmax(1)
            last = len(days) - 1 - observed[:, ::-1].argmax(1)
            start = U[rows, beg]
            end = U[rows, last]
            span = days[last] - days[beg]
            chg = np.where(count >= 2, end - start, np.nan)
            # Reduce only this person's observations. Padded dates depend on other records.
            import math

            def person_totals(data, dates):
                values = np.empty((len(data), 3))
                weights = [math.exp(max(-40.0, min(0.0, (float(day) - 99.0) / 28.0))) for day in dates]
                for r, row in enumerate(data):
                    ix = np.flatnonzero(np.isfinite(row))
                    vals = [float(row[k]) for k in ix]
                    mu = math.fsum(vals) / max(1, len(ix))
                    total = math.fsum(weights[k] for k in ix)
                    weighted = math.fsum(float(row[k]) * weights[k] for k in ix) / max(1.0e-12, total)
                    centered = math.fsum((v - mu) ** 2 for v in vals)
                    values[r] = (mu, weighted, centered)
                return values.T

            mean, wmean, squared = person_totals(U, days)
            f[col + "_delta"] = chg
            f[col + "_time_adjusted"] = chg * 56.0 / (14.0 + span)
            f[col + "_last_vs_mean"] = np.where(count >= 2, end - mean, np.nan)
            f[col + "_recent_change"] = np.where(count >= 2, wmean - start, np.nan)
            if table not in ("QS1", "QS2"):
                high = np.where(observed, U, -np.inf).max(1)
                low = np.where(observed, U, np.inf).min(1)
                f[col + "_fall_from_peak"] = np.where(count >= 2, end - high, np.nan)
                f[col + "_rise_from_trough"] = np.where(count >= 2, end - low, np.nan)
                f[col + "_early_to_late"] = np.where(
                    (count >= 2) & (days[beg] <= 14) & (days[last] >= 57), chg, np.nan
                )
                f[col + "_mid_excursion"] = np.where(count >= 3, mean - 0.5 * (start + end), np.nan)
                f[col + "_dispersion"] = np.where(
                    count >= 2,
                    np.sqrt(squared / np.maximum(count - 1, 1)),
                    np.nan,
                )
                f[col + "_post56"] = np.where((count >= 1) & (days[last] >= 57), end, np.nan)
                f[col + "_last_day"] = np.where(count >= 1, days[last], np.nan)
    f["functional_burden"] = f["SCORE3_delta"] - f["SCORE2_delta"]
    f["joint_burden"] = f["SCORE4_delta"] - f["SCORE5_delta"]
    f["qol_agreement"] = np.sign(f["functional_burden"]) * np.sign(f["joint_burden"])
    f["pulse_pressure"] = f["SYSBP_delta"] - f["DIABP_delta"]
    f["heart_rate_pair"] = f["HRTRATE_delta"] - f["EGHEARTRAT_delta"]
    f["status_weight"] = f["ECOG_delta"] * f["WEIGHT_delta"]
    f["status_qol"] = f["ECOG_delta"] * f["functional_burden"]
    f["qol_weight"] = f["SCORE1_delta"] * f["WEIGHT_delta"]
    f["qt_action"] = f["QTCFTIME_delta"] * d.AEACNRIB.notna().to_numpy(float)
    f["grade_status"] = d.HISTGRAD.where(d.HISTGRAD.le(4)).to_numpy() * f["ECOG_post56"]
    f["joint_record_count"] = np.sum(
        np.stack(
            [
                np.isfinite(f[k + "_delta"])
                for k in ["SCORE1", "SCORE4", "ECOG", "WEIGHT", "HRTRATE", "QTCFTIME"]
            ]
        ),
        axis=0,
    )
    return pd.DataFrame(f, index=d.index).add_prefix("visit_")

def tabular_views(source, x):
    assert x.index.equals(source["Main"].index)
    core = x.filter(
        regex="^(base__|health__|safety__|hist__|vital__|course__|qol__|ecg__|process__.*(visits|last|first)$)"
    )
    views = {
        "base": core,
        "counts": group_concentration(source["Main"]),
        "path": treatment_path(source),
        "trajectory": longitudinal_change(source),
    }
    for k, W in views.items():
        assert W.index.equals(x.index) and W.columns.is_unique
        assert not set(ps.TARGET + [ps.ID, "STUDYTYPE"]) & set(W.columns)
        assert not np.isinf(W.to_numpy(float)).any()
    return views

import numpy as np

import pandas as pd

EP_CATS = ("med", "rad", "sur")

SIGNALS = ("counts", "path", "trajectory", "episode", "alignment", "context")

def merge_courses(records, gap=30.0):
    """Treat simultaneous records collectively. An episode spans the earliest start to the latest end."""
    out = []
    for a, b, mod in sorted(records):
        if not (np.isfinite(a + b) and a <= b and b <= 99.0):
            raise ValueError("Invalid prior interval")
        if not out or a > out[-1][1] + gap:
            out.append([a, b, [mod]])
        else:
            out[-1][1] = max(out[-1][1], b)
            out[-1][2].append(mod)
    return out

def episode_vector(records, init):
    def kind(ep):
        return sum(2**h for h in set(ep[2]))

    rec = sorted(records)
    windows = merge_courses(rec)
    exact = merge_courses(rec, 0.0)
    distant = merge_courses(rec, 180.0)
    spans = np.array([b - a for a, b, cat in windows])
    union = sum([b - a for a, b, cat in exact], 0.0)
    gaps = np.array([cur[0] - prev[1] for prev, cur in zip(windows, windows[1:])])
    uncovered = np.nan if not windows else max(0.0, -windows[-1][1])
    xp0 = windows[0][0] if windows else np.nan
    xp1 = windows[-1][1] if windows else np.nan
    origin = max(0.0, xp0 - init) if windows and np.isfinite(init) else np.nan
    unique = np.array([kind(v) for v in windows])
    per = np.array([len(v[2]) for v in windows])
    hist = lambda z: np.log1p(np.maximum(0.0, z) / 30.0)

    def distance(k, l):
        a, b = [(v[0], v[1]) for v in rec if v[2] == k], [(v[0], v[1]) for v in rec if v[2] == l]
        values = [max(c - v, u - d, 0.0) for u, v in a for c, d in b]
        return hist(min(values)) if values else np.nan

    longest = max(np.r_[gaps, uncovered].tolist()) if windows else np.nan
    d = dict(
        episodes=len(windows),
        remote=len(distant),
        separate=len(exact),
        entries=len(rec),
        gap_count=len(gaps),
        return_180=(gaps > 180.0).sum(),
        return_730=(gaps > 730.0).sum(),
        gap_max=hist(gaps.max()) if len(gaps) else np.nan,
        gap_last=hist(gaps[-1]) if len(gaps) else np.nan,
        gap_change=hist(gaps[-1]) - hist(gaps[0]) if len(gaps) > 1 else np.nan,
        last_wait=hist(uncovered),
        first_wait=hist(origin),
        longest_wait=hist(longest),
        span=hist(xp1 - xp0),
        latest_length=hist(spans[-1]) if len(spans) else np.nan,
        covered=hist(union),
        span_change=hist(spans[-1]) - hist(spans[0]) if len(spans) > 1 else np.nan,
        coverage=union / max(1.0, xp1 - xp0) if windows else np.nan,
        episode_rate=len(windows) / (1.0 + abs(init) / 365.0),
        last_vs_previous_gap=hist(uncovered) - hist(gaps[-1]) if len(gaps) else np.nan,
        has_record_after_start=float(xp1 > 0.0) if windows else np.nan,
        simultaneous=sum(len(set(ep[2])) >= 2 for ep in exact),
        multi_type=sum(len(set(ep[2])) >= 2 for ep in windows),
        repeated_type=sum(len(ep[2]) > len(set(ep[2])) for ep in windows),
        same_set=np.sum(unique[1:] == unique[:-1]),
        different_set=np.sum(unique[1:] != unique[:-1]),
        new_type=np.sum([bool(set(y[2]) - set(x[2])) for x, y in zip(windows, windows[1:])]),
        return_type=np.sum([bool(set(y[2]) & set(x[2])) for x, y in zip(windows, windows[1:])]),
        last_n=per[-1] if len(per) else 0.0,
        max_n=per.max() if len(per) else 0.0,
        repeated_last=(per[-1] > len(set(windows[-1][2]))) if windows else False,
        med_to_rad=distance(0, 1),
        med_to_sur=distance(0, 2),
        rad_to_sur=distance(1, 2),
    )
    for k, mod in enumerate(EP_CATS):
        idx = [h for h, v in enumerate(windows) if k in v[2]]
        d["only_" + mod] = sum(v == 2**k for v in unique)
        d["first_" + mod] = int(0 in idx)
        d["last_" + mod] = int(len(windows) - 1 in idx)
        d["repeat_" + mod] = max(0, len(idx) - 1)
        d["recency_" + mod] = hist(-windows[idx[-1]][1]) if idx else np.nan
        for l, mod2 in enumerate(EP_CATS):
            d[mod + "_then_" + mod2] = sum(
                k in x[2] and l in y[2] for x, y in zip(windows, windows[1:])
            )
    return d

def episodes(S):
    d = S["Main"]
    gathered = {key: [] for key in d.index}
    specs = [
        ("PriorMED", "PTMEDSTARTDAY", "PTMEDENDDAY"),
        ("PriorRAD", "RADIOSTARTDAY", "RADIOENDDAY"),
        ("PriorSUR", "SURGERYDAY", "SURGERYDAY"),
    ]
    for num, (name, lo, hi) in enumerate(specs):
        v = S[name]
        for key, a, b in zip(v.index, v[lo], v[hi]):
            if np.isfinite(a + b) and a <= b:
                gathered[key].append((float(a), float(b), num))
    return pd.DataFrame(
        [episode_vector(gathered[key], init) for key, init in d.STAGEINITDAY.items()], index=d.index
    ).add_prefix("episode_")

def aligned(S):
    d = S["Main"]
    spec = {
        "VS": ["HRTRATE", "WEIGHT", "SYSBP", "DIABP", "HEIGHT"],
        "ECOG": ["ECOG"],
        "ECG": ["QTCFTIME", "QTINTERV", "EGHEARTRAT"],
        "QS1": ["SCORE1", "SCORE2", "SCORE3"],
        "QS2": ["SCORE4", "SCORE5"],
    }
    days = {}
    values = {}
    features = {}
    for table, cols in spec.items():
        key = VISIT[table]
        w = S[table].reset_index()
        id0 = w.columns[0]
        frame = w.groupby([id0, key])[cols].mean().reset_index()
        for period in ("early", "late"):
            # Choose dates, then look up values. Missing channels on a chosen day stay missing.
            if period == "early":
                active = frame.loc[frame[key].between(-28.0, 28.0)].copy()
                active["priority"] = (active[key] - 1.0).abs()
            else:
                active = frame.loc[frame[key].between(57.0, 99.0)].copy()
                active["priority"] = -active[key]
            active = (
                active.sort_values(["priority", key])
                .drop_duplicates(id0)
                .set_index(id0)
                .reindex(d.index)
            )
            days[table, period] = active[key].to_numpy(float)
            for col in cols:
                values[col, period] = active[col].to_numpy(float)
            for k in cols:
                features[k + "_" + period] = values[k, period]

    def measured(x, period):
        return values[x, period]

    def mask(l, r, period):
        return np.abs(days[l, period] - days[r, period]) <= 14.0

    def ch(col):
        return measured(col, "late") - measured(col, "early")

    for period in ("early", "late"):
        v = lambda col: measured(col, period)
        h = v("HEIGHT")
        features["weight_height_" + period] = v("WEIGHT") / (np.maximum(h, 1.0) / 100.0) ** 2
        features["pulse_gap_" + period] = v("SYSBP") - v("DIABP")
        features["pulse_scaled_" + period] = v("HRTRATE") / np.maximum(v("SYSBP"), 1.0)
        features["heart_diff_" + period] = np.where(
            mask("VS", "ECG", period), v("HRTRATE") - v("EGHEARTRAT"), np.nan
        )
        features["time_dispersion_" + period] = np.sum(
            np.stack([np.isfinite(days[k, period]) for k in VISIT]), axis=0
        )
        features["paired_" + period] = np.sum(
            np.stack([mask(k, h, period) for ix, k in enumerate(VISIT) for h in list(VISIT)[:ix]]),
            axis=0,
        )
        for qa in range(1, 6):
            name = "SCORE" + str(qa)
            hdr = "QS1" if qa < 4 else "QS2"
            good = mask(hdr, "ECOG", period)
            features[name + "_by_ecog_" + period] = np.where(
                good, (v(name) - 50.0) * v("ECOG"), np.nan
            )
            features[name + "_if_low_ecog_" + period] = np.where(
                good & (v("ECOG") < 1.0), v(name), np.nan
            )
        for qa, qb in [(1, 4), (1, 5), (2, 5), (3, 4)]:
            p, q = v("SCORE" + str(qa)), v("SCORE" + str(qb))
            features[f"Q{qa}_{qb}_diff_" + period] = np.where(
                mask("QS1", "QS2", period), p - q, np.nan
            )
    weight = 100.0 * ch("WEIGHT") / np.maximum(measured("WEIGHT", "early"), 1.0)
    features["relative_weight"] = weight
    for name in ["pulse_gap", "pulse_scaled", "heart_diff", "weight_height"]:
        features[name + "_shift"] = features[name + "_late"] - features[name + "_early"]
    for l, r in [("VS", "ECOG"), ("QS1", "ECOG"), ("QS2", "ECOG"), ("ECG", "VS"), ("QS1", "QS2")]:
        good = mask(l, r, "early") & mask(l, r, "late")
        features[l + "_" + r + "_both"] = good
        for x in spec[l]:
            if x == "HEIGHT":
                continue
            u = weight if x == "WEIGHT" else ch(x)
            for y in spec[r]:
                if y == "HEIGHT":
                    continue
                v = weight if y == "WEIGHT" else ch(y)
                tag = x + "_vs_" + y
                features[tag + "_cross"] = np.where(good, u * v, np.nan)
                features[tag + "_direction"] = np.where(good, np.sign(u) * np.sign(v), np.nan)
                if y == "ECOG":
                    features[tag + "_unchanged"] = np.where(good & (v == 0.0), u, np.nan)
    for k in ["VS", "ECOG", "QS1", "QS2", "ECG"]:
        spread = days[k, "late"] - days[k, "early"]
        features[k + "_span"] = spread
        for name in spec[k]:
            if name == "HEIGHT":
                continue
            features[name + "_rate"] = ch(name) * 84.0 / np.maximum(28.0, spread)
    return pd.DataFrame(features, index=d.index).add_prefix("alignment_")

def contextual(S, vis, ep):
    d = S["Main"]
    code = {k: d["METALOC" + str(k)].to_numpy(float) for k in range(1, 7)}
    sites = sum(code.values())
    prior = ep.episode_episodes.gt(0.0).to_numpy(float)
    hist = np.log1p(np.maximum(0.0, -d.STAGEINITDAY.to_numpy(float)) / 365.0)
    a, b = d.STAGEINIT, d.STAGEBSL
    known = (a.notna() & b.notna()).to_numpy()
    modifiers = {
        "stage_diff": np.where(known, (a != b).to_numpy(float), np.nan),
        "initial8": np.where(a.notna(), a.eq(8).to_numpy(float), np.nan),
        "history_years": hist,
        "prior": prior,
        "recurrent": ep.episode_remote.gt(1.0).to_numpy(float),
        "prior_med": S["Main"].index.isin(S["PriorMED"].index).astype(float),
        "action_recorded": d.AEACNRIB.notna().to_numpy(float),
        "action_2": d.AEACNRIB.eq(2.0).to_numpy(float),
        "late_coverage": vis.alignment_time_dispersion_late.to_numpy(float),
        "coverage_shift": (
            vis.alignment_time_dispersion_late - vis.alignment_time_dispersion_early
        ).to_numpy(float),
        "ecog_observed": vis.alignment_ECOG_late.notna().to_numpy(float),
        "weight_observed": vis.alignment_relative_weight.notna().to_numpy(float),
    }
    for k in range(1, 5):
        modifiers["therapy" + str(k)] = d["THERAPY" + str(k)].to_numpy(float)
    result = {}
    for k, raw in code.items():
        result[f"only_{k}"] = raw * (sites == 1.0)
        result[f"additional_{k}"] = raw * np.maximum(0.0, sites - 1.0)
        for h in range(1, k):
            result[f"pair_{h}_{k}"] = raw * code[h]
    for k, raw in list(code.items()) + [("total", sites)]:
        for name, v in modifiers.items():
            result[f"{k}_with_{name}"] = raw * v
    for name in ("history_years", "prior_med", "stage_diff", "action_recorded", "action_2"):
        for k in range(1, 5):
            result[f"{name}_therapy{k}"] = modifiers[name] * modifiers[f"therapy{k}"]
    for k in ("initial8", "stage_diff", "prior_med", "recurrent", "action_2"):
        result[k + "_short_record"] = modifiers[k] * np.exp(-hist)
    return pd.DataFrame(result, index=d.index).add_prefix("context_")

def creative_frames(S):
    ep = episodes(S)
    vis = aligned(S)
    ctx = contextual(S, vis, ep)
    out = dict(episode=ep, alignment=vis, context=ctx)
    for k, v in out.items():
        assert v.index.equals(S["Main"].index) and v.columns.is_unique
        assert np.isfinite(v.fillna(0.0).to_numpy(float)).all()
    return out

import numpy as np

from scipy.special import expit

from sklearn.ensemble import ExtraTreesRegressor

from catboost import CatBoostRegressor

import xgboost as xgb

import lightgbm as lgb

VIEW_KEYS = ("base", "counts", "path", "trajectory")

EXPERTS = (
    "cat_core",
    "cat_counts",
    "cat_path",
    "cat_trajectory",
    "cat_all",
    "xgb_aft",
    "lgb_order",
    "extra_km",
    "hazard_net",
)

def training_view(left, right, check=False):
    """Fixed support rules and medians are fitted only on the left matrix."""
    a = np.asarray(left, float)
    b = np.asarray(right, float)
    assert a.ndim == 2 and b.shape[1] == a.shape[1]
    obs = np.isfinite(a).sum(0)
    take = obs >= 15
    a = a[:, take]
    b = b[:, take]
    obs = obs[take]
    med = np.nanmedian(a, axis=0)
    flags = obs <= len(a) - 15
    miss = np.isnan(a)
    A = np.where(miss, med, a)
    B = np.where(np.isnan(b), med, b)
    # Include missingness indicators. A missing measurement is different from the median.
    A = np.column_stack([A, miss[:, flags]])
    B = np.column_stack([B, np.isnan(b[:, flags])])
    sd = A.std(0)
    center = A.mean(0)
    nonconstant = sd > 1.0e-8
    Z = (A[:, nonconstant] - center[nonconstant]) / sd[nonconstant]
    Q = (B[:, nonconstant] - center[nonconstant]) / sd[nonconstant]
    # Remove identical standardized columns, including repeated missing-value indicators.
    # Only training values can decide whether two columns are the same.
    R = np.ascontiguousarray(np.round(Z, 7).T)
    R[R == 0.0] = 0.0
    _, keep = np.unique(
        R.view(np.dtype((np.void, R.dtype.itemsize * R.shape[1]))).ravel(), return_index=True
    )
    keep = np.sort(keep)
    Z = np.ascontiguousarray(Z[:, keep].clip(-5.0, 5.0))
    Q = np.ascontiguousarray(Q[:, keep].clip(-5.0, 5.0))
    if check:
        l, r = training_view(left, right[-1:], False)
        np.testing.assert_array_equal(Z, l)
        np.testing.assert_allclose(Q[-1:], r, atol=1.0e-10, rtol=0.0)
    assert (
        np.isfinite(Z).all()
        and np.isfinite(Q).all()
        and len(Z) == len(left)
        and len(Q) == len(right)
    )
    return Z, Q

def boosted_cox(A, B, t, e, seed):
    label = np.where(e == 1.0, t - 99.0, 99.0 - t)
    assert (np.abs(label) > 0.0).all()
    m = CatBoostRegressor(
        iterations=96,
        depth=4,
        learning_rate=0.045,
        l2_leaf_reg=6.0,
        rsm=0.58,
        border_count=32,
        loss_function="Cox",
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    m.fit(A, label)
    return m.predict(B, prediction_type="RawFormulaVal", thread_count=1)

def accelerated_tree(A, B, t, e, seed, check=False):
    """An event reveals its exact time. Censoring supplies only a lower bound."""
    lower = t - 99.0
    upper = np.where(e == 1.0, lower, np.inf)
    d = xgb.DMatrix(A, nthread=1)
    d.set_float_info("label_lower_bound", lower)
    d.set_float_info("label_upper_bound", upper)
    recent = float(np.median(lower))
    params = dict(
        objective="survival:aft",
        eval_metric="aft-nloglik",
        aft_loss_distribution="logistic",
        aft_loss_distribution_scale=0.85,
        max_depth=3,
        eta=0.046,
        min_child_weight=8.0,
        reg_lambda=4.0,
        reg_alpha=0.1,
        subsample=0.86,
        colsample_bynode=0.56,
        tree_method="hist",
        max_bin=40,
        base_score=recent,
        seed=seed,
        nthread=1,
    )
    m = xgb.train(params, d, num_boost_round=96, verbose_eval=False)
    q = xgb.DMatrix(B, nthread=1)
    v = m.predict(q, output_margin=True)
    if check:
        np.testing.assert_allclose(np.exp(v), m.predict(q), rtol=2.0e-6, atol=1.0e-5)
    return -v.astype(float)

def pair_derivatives(t, e):
    # All and only comparable pairs, including events tied with a censoring time.
    a, b = np.where((e[:, None] == 1.0) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0.0))))
    n = len(t)
    assert len(a) > 0
    # Normalize by the mean number of comparisons per person to stabilize tree penalties.
    weight = n / len(a)

    def derivatives(p, training):
        z = expit(p[b] - p[a])
        h = z * (1.0 - z)
        grad = (np.bincount(b, z, minlength=n) - np.bincount(a, z, minlength=n)) * weight
        diag = (np.bincount(b, h, minlength=n) + np.bincount(a, h, minlength=n)) * weight
        return grad, np.maximum(diag, 1.0e-8)

    def objective(p):
        return weight * np.logaddexp(0.0, p[b] - p[a]).sum()

    return derivatives, objective

def ordered_tree(A, B, t, e, seed, check=False):
    fn, loss = pair_derivatives(t, e)
    if check:
        probe = np.random.default_rng(515).normal(size=len(t))
        grad, diag = fn(probe, None)
        for k in [0, len(t) // 2, len(t) - 1]:
            up = probe.copy()
            low = probe.copy()
            up[k] += 0.0001
            low[k] -= 0.0001
            np.testing.assert_allclose(
                (loss(up) - loss(low)) / 0.0002, grad[k], atol=1.0e-6, rtol=1.0e-6
            )
            np.testing.assert_allclose(
                (fn(up, None)[0][k] - fn(low, None)[0][k]) / 0.0002,
                diag[k],
                atol=1.0e-6,
                rtol=1.0e-6,
            )
        assert abs(grad.sum()) < 1.0e-7 and np.all(diag > 0.0)
    params = dict(
        objective=fn,
        metric="None",
        learning_rate=0.044,
        max_depth=3,
        num_leaves=7,
        feature_fraction=0.61,
        max_bin=32,
        min_data_in_leaf=27,
        lambda_l2=5.0,
        min_gain_to_split=0.01,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        num_threads=1,
        seed=seed,
    )
    data = lgb.Dataset(A, label=e, params={"feature_pre_filter": False})
    bst = lgb.train(params, data, num_boost_round=64)
    return bst.predict(B, raw_score=True, num_threads=1)

def time_score(t, e, check=False):
    """Training KM imputation of log time among survivors, restricted to the last observed day plus one."""
    days, ind = np.unique(t, return_inverse=True)
    n = np.cumsum(np.bincount(ind)[::-1])[::-1]
    event = np.bincount(ind, e, minlength=len(days))
    survival = np.cumprod(1.0 - event / n)
    masses = np.r_[-np.diff(np.r_[1.0, survival]), survival[-1]]
    points = np.log(np.r_[days, days[-1] + 1.0] - 99.0)
    after = np.cumsum((masses * points)[::-1])[::-1][1:] / np.maximum(survival, 1.0e-12)
    out = np.where(e == 1.0, points[ind], after[ind])
    assert np.isfinite(out).all() and np.all(out + 1.0e-9 >= np.log(t - 99.0))
    if check:
        np.testing.assert_allclose(masses.sum(), 1.0, atol=1.0e-12)
        for k in np.flatnonzero(e == 0.0)[::31]:
            j = ind[k] + 1
            np.testing.assert_allclose(
                out[k], np.average(points[j:], weights=masses[j:]), atol=1.0e-10, rtol=0.0
            )
    return -out

def randomized_trees(A, B, t, e, seed, check=False):
    y = time_score(t, e, check)
    forest = ExtraTreesRegressor(
        n_estimators=108,
        max_depth=8,
        min_samples_leaf=13,
        max_features=0.18,
        n_jobs=1,
        random_state=seed,
    )
    forest.fit(A, y, sample_weight=0.6 + 0.4 * e)
    return forest.predict(B)

def survival_net(A, B, t, e, seed, check=False):
    """Two small tanh networks. Each learns a shared effect and interval-specific log hazards."""
    n, p = A.shape
    cuts = np.array([99.0, 180.0, 270.0, 365.0, 540.0, 730.0, 1095.0, 1500.0, max(2600.0, t.max())])
    k = len(cuts) - 1
    exposure = np.maximum(0.0, np.minimum(t[:, None], cuts[1:]) - cuts[:-1])
    events = np.zeros_like(exposure)
    events[np.arange(n), np.searchsorted(cuts[1:], t)] = e
    assert np.max(np.abs(exposure.sum(1) - (t - 99.0))) < 1.0e-9 and events.sum() == e.sum()
    base = (0.5 + events.sum(0)) / (60.0 + exposure.sum(0))
    scale = exposure * base
    # Give more influence to intervals with more observed event comparisons in training.
    compare = ((e[:, None] == 1.0) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0.0)))).sum(1)
    w = events.T.dot(compare)
    w = w / w.sum()
    # Limit the contribution of high-dimensional inputs through width and weight decay.
    a = A / np.sqrt(p)
    b = B / np.sqrt(p)
    transform = np.vstack([np.ones((1, k)), 0.5 * np.eye(k)])

    def predict(x, param):
        W, u, V, c = param
        H = np.tanh(x.dot(W) + u)
        return (H.dot(V) + c).dot(transform), H

    def objective(param):
        W, u, V, c = param
        raw, H = predict(a, param)
        rate = np.exp(np.clip(raw, -18.0, 18.0)) * scale
        diff = (rate - events) / n
        h = diff.dot(transform.T)
        g = h.dot(V.T) * (1.0 - H * H)
        reg = [0.000045, 0.003, 0.022, 0.015]
        loss = (rate - events * raw).sum() / n + 0.5 * sum(
            u0 * np.square(z).sum() for u0, z in zip(reg, param)
        )
        grad = [a.T.dot(g), g.sum(axis=0), H.T.dot(h), h.sum(axis=0)]
        return loss, [z + w0 * p0 for z, w0, p0 in zip(grad, reg, param)]

    result = []
    for run in range(2):
        rng = np.random.default_rng(seed + run * 9911)
        param = [
            rng.normal(size=(p, 16)) * 0.38,
            np.zeros(16),
            rng.normal(size=(16, k + 1)) * 0.06,
            np.zeros(k + 1),
        ]
        m = [np.zeros_like(v) for v in param]
        s = [v.copy() for v in m]
        start, g = objective(param)
        if check:
            u = [rng.normal(size=v.shape) * 1.0e-5 for v in param]
            lo = objective([v - q for v, q in zip(param, u)])[0]
            hi = objective([v + q for v, q in zip(param, u)])[0]
            np.testing.assert_allclose(
                (hi - lo) / 2.0, sum(np.sum(v * q) for v, q in zip(g, u)), atol=2.0e-8, rtol=1.0e-6
            )
        for it in range(1, 81):
            v, grad = objective(param)
            step = 0.012 * (0.3 + 0.7 * np.cos(0.5 * np.pi * it / 80.0) ** 2)
            for a0, b0, x0, y0 in zip(m, s, param, grad):
                a0 *= 0.9
                a0 += 0.1 * y0
                b0 *= 0.999
                b0 += 0.001 * y0 * y0
                x0 -= step * (a0 / (1.0 - 0.9**it)) / (np.sqrt(b0 / (1.0 - 0.999**it)) + 1.0e-8)
        assert np.isfinite(v) and v < start
        result.append(predict(b, param)[0].dot(w))
    return np.mean(result, axis=0)

def diverse_experts(X, i, j, t, e, seed=550911, check=False):
    """The fitter sees only fitting labels. Calibration is learned later from inner predictions."""
    assert set(X) == set(VIEW_KEYS)
    assert (
        len(t) == len(e) == len(i) and len(j) > 0 and len(np.unique(np.r_[i, j])) == len(i) + len(j)
    )
    assert set(np.unique(e)) == {0, 1} and np.min(t) > 99 and np.isfinite(t).all()
    pairs = {k: training_view(X[k][i], X[k][j], check) for k in VIEW_KEYS}

    def join(cols):
        return [
            np.ascontiguousarray(np.column_stack([pairs[k][ix] for k in cols])) for ix in [0, 1]
        ]

    views = {
        "cat_core": ["base"],
        "cat_counts": ["base", "counts"],
        "cat_path": ["base", "path"],
        "cat_trajectory": ["base", "trajectory"],
        "cat_all": list(VIEW_KEYS),
    }
    predictions = {}
    for name, keys in views.items():
        A, B = join(keys)
        predictions[name] = boosted_cox(A, B, t, e, seed)
    predictions["xgb_aft"] = accelerated_tree(A, B, t, e, seed, check)
    predictions["lgb_order"] = ordered_tree(A, B, t, e, seed, check)
    predictions["extra_km"] = randomized_trees(A, B, t, e, seed, check)
    predictions["hazard_net"] = survival_net(A, B, t, e, seed, check)
    assert tuple(predictions) == EXPERTS and np.isfinite(list(predictions.values())).all()
    assert all(len(val) == len(j) for val in predictions.values())
    return predictions

import numpy as np

from scipy.special import expit, ndtr, ndtri, softmax

from scipy.optimize import minimize

def training_pairs(t, e, f):
    a, b = np.where(
        (e[:, None] == 1.0)
        & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0.0)))
        & (f[:, None] == f)
    )
    assert len(a) > 0 and np.all(f[a] == f[b])
    return a, b

def normal_map(A, B):
    # The reference distribution contains only inner out-of-fold risks.
    def transform(c, v):
        u = np.sort(c)
        r = 0.5 * (np.searchsorted(u, v, side="left") + np.searchsorted(u, v, side="right"))
        return ndtri((r + 0.5) / (len(c) + 1.0))

    return np.column_stack([transform(u, v) for u, v in zip(A.T, B.T)])

def transform_both(P, Q, func, kind="raw"):
    assert np.isfinite(P).all() and np.isfinite(Q).all()
    if kind == "clip":
        low, high = np.quantile(P, [0.01, 0.99], axis=0)
        P, Q = np.clip(P, low, high), np.clip(Q, low, high)
    elif kind == "normal":
        P, Q = normal_map(P, P), normal_map(P, Q)
    elif kind != "raw":
        raise ValueError(kind)
    center, slope = rescale_scores(P, func)
    A = (P - center) * slope
    B = (Q - center) * slope
    assert np.isfinite(A).all() and np.isfinite(B).all()
    return A, B, slope

import numpy as np

import numpy as np

from scipy.special import expit

from scipy.optimize import minimize

FEATURE_GROUPS = {
    **{k: (k,) for k in SIGNALS[:3]},
    "initial": SIGNALS[:3],
    **{k: (k,) for k in SIGNALS[3:]},
    "joint": SIGNALS[3:],
    "six": SIGNALS,
}

DIRECT = tuple("f_" + group + "_" + loss for group in FEATURE_GROUPS for loss in ("cox", "pair"))

SHUFFLED = ("permute_cox", "permute_pair")

def new_inputs(X, i, j, check=False):
    """Scale each block to unit mean squared row norm in the training data."""
    parts = {}
    for k in SIGNALS:
        left, right = training_view(X[k][i], X[k][j], check)
        mean = left.mean(0)
        norm = np.sqrt(np.sum((left - mean) ** 2) / len(i))
        if norm < 1.0e-10:
            parts[k] = np.zeros((len(i) + len(j), 1))
        else:
            parts[k] = np.ascontiguousarray((np.vstack([left, right]) - mean) / norm)
            np.testing.assert_allclose(
                np.sum(parts[k][: len(i)] ** 2) / len(i), 1.0, rtol=0.0, atol=1.0e-10
            )
    return parts

def correct_features(X, i, j, t, e, f, oo, query, check=False, negative=True):
    """All risk sets and comparable pairs belong to a training subset. No group sees its own outcomes."""
    n = len(i)
    assert n == len(t) == len(e) == len(oo) == len(f) and len(j) == len(query)
    assert not len(np.intersect1d(i, j)) and len(np.unique(f)) in (3, 4)
    parts = new_inputs(X, i, j, check)
    cox, _ = odds_objective(t, e, f)
    center, slope = rescale_scores(oo[:, None], cox)
    slope = float(slope[0])
    assert slope > 0.01
    anchor = (oo - center[0]) * slope
    a, b = training_pairs(t, e, f)
    pair_weight = np.exp(-0.5 * ((anchor[a] - anchor[b]) / 0.6) ** 2)
    pair_weight /= pair_weight.sum()

    def pair(z):
        dif = z[a] - z[b]
        u = pair_weight * expit(-dif)
        return float(np.sum(pair_weight * np.logaddexp(-dif, 0.0))), np.bincount(
            b, u, minlength=n
        ) - np.bincount(a, u, minlength=n)

    def fit(A, B, fn, reg):
        def objective(coef):
            ll, g = fn(anchor + A.dot(coef))
            return float(ll + 0.5 * reg * coef.dot(coef)), A.T.dot(g) + reg * coef

        init = np.zeros(A.shape[1])
        if check:
            finite_difference(objective, init)
        fit = minimize(
            objective,
            init,
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=180, maxls=45, gtol=1.0e-7, ftol=1.0e-13),
        )
        assert fit.success and np.max(np.abs(fit.jac)) < 2.0e-6
        shift = 0.5 * B.dot(fit.x) / slope
        return query + shift, dict(
            columns=len(init),
            max_gradient=float(np.max(np.abs(fit.jac))),
            step_sd=float(np.std(shift)),
            slope=slope,
            iterations=int(fit.nit),
        )

    results = {}
    logs = {}
    for name, group in FEATURE_GROUPS.items():
        C = np.ascontiguousarray(np.column_stack([parts[k] for k in group]) / np.sqrt(len(group)))
        A, B = C[:n], C[n:]
        for tag, fn, reg in [("cox", cox, 0.13), ("pair", pair, 0.045)]:
            k = "f_" + name + "_" + tag
            results[k], logs[k] = fit(A, B, fn, reg)
    if negative:
        # Shuffle features among fitting patients only. Refit against the correct reference risk.
        A0 = A[np.random.default_rng(7183901).permutation(n)]
        for tag, fn, reg in [("cox", cox, 0.13), ("pair", pair, 0.045)]:
            k = "permute_" + tag
            results[k], logs[k] = fit(A0, B, fn, reg)
    assert (
        tuple(results) == DIRECT + (SHUFFLED if negative else ())
        and np.isfinite(list(results.values())).all()
    )
    if check and len(j) > 1:
        use = np.array([len(j) - 1, 0])
        base, _ = correct_features(X, i, j[use], t, e, f, oo, query[use], False, negative)
        for k, risk in results.items():
            np.testing.assert_allclose(risk[use], base[k], atol=1.0e-9, rtol=0.0, err_msg=k)
    return results, logs

import numpy as np

from scipy.special import softmax

FAMILY_PORT = (PORTABLE[:5], PORTABLE[5:], EXPERTS[4:], DIRECT)

FAMILY_FULL = FAMILY_PORT + (FULL[7:],)

from pathlib import Path

import numpy as np

import pandas as pd

def read_inputs(root, split):
    """Use only the patient-table predictors and through-day-99 history."""
    raw = early_tables(root, split)
    people, x = enrich(root, split)
    assert people.index.equals(raw["Main"].index)
    extra = tabular_views(raw, x)
    block = creative_frames(raw)
    return people, extra, block

def arrays_of_prediction(root, train_keys, registry_keys):
    """The empty and synthetic test cases use the same path as full registry data."""
    train, X, F = read_inputs(root, "train")
    test, Y, G = read_inputs(root, "test")
    assert train.index.equals(train_keys)
    assert test.index[test.STUDYTYPE == 2].equals(registry_keys)

    def join(lhs, rhs):
        assert tuple(lhs) == tuple(rhs)
        d = {}
        for k, v in lhs.items():
            w = rhs[k]
            assert v.columns.equals(w.columns)
            d[k] = np.vstack([v.to_numpy(float), w.loc[registry_keys].to_numpy(float)])
        return d

    features = join(X, Y)
    creative = {k: v for k, v in features.items() if k != "base"}
    creative.update(join(F, G))
    return features, creative

def fit_diverse_tiers(X, S, i, j, t, e, tiers, check=False):
    """Fit all 30 inputs with four held-out groups within training."""
    assert len(t) == len(e) == len(i) and len(j) > 0 and not len(set(i) & set(j))
    assert tuple(tiers["inner"]) == PORTABLE and set(tiers["models"]) == set(PORTABLE)
    f = tiers["fold"]
    lower = tiers["lower"]
    z = {k: tiers["inner"][k] for k in PORTABLE}
    q = {k: tiers["models"][k] for k in PORTABLE}
    assert len(f) == len(i) and np.array_equal(np.unique(f), np.arange(4))
    z.update({k: np.full(len(i), np.nan) for k in EXPERTS + DIRECT})
    for h in range(4):
        u, v = np.flatnonzero(f != h), np.flatnonzero(f == h)
        P = diverse_experts(X, i[u], i[v], t[u], e[u], check=check and h == 0)
        old = np.full(len(i), np.nan)
        for k in range(4):
            if k != h:
                old[f == k] = lower[h, k]
        assert np.isfinite(old[u]).all() and np.isnan(old[v]).all()
        inner_fold = np.unique(f[u], return_inverse=True)[1]
        A, logs = correct_features(
            S,
            i[u],
            i[v],
            t[u],
            e[u],
            inner_fold,
            old[u],
            z["complete"][v],
            check=check and h == 0,
            negative=False,
        )
        for k, y in {**P, **A}.items():
            z[k][v] = y
    assert np.isfinite(list(z.values())).all()
    q.update(diverse_experts(X, i, j, t, e, check=check))
    updates, logs = correct_features(
        S, i, j, t, e, f, z["complete"], q["complete"], check=check, negative=False
    )
    q.update(updates)
    assert tuple(z) == tuple(q)
    return dict(models=q, inner=z)

def lower_registry_from_train(root, d, t, e, f):
    """For an older seven-model module that did not export its six lower fits."""
    _, x = enrich(root, "train")
    assert x.index.equals(d.index)
    clk = timing(root, "train", x.index)
    fr = state_frame(root, "train", x.index)
    ev = cp.medication_pairs(root, "train", x.index)
    out = {}
    for h in range(4):
        for k in range(h + 1, 4):
            i = np.flatnonzero((f != h) & (f != k))
            u, v = np.flatnonzero(f == h), np.flatnonzero(f == k)
            p = expert_fit(x, clk, fr, ev, i, np.r_[u, v], t[i], e[i], complete_only=True)[
                "complete"
            ]
            out[h, k] = p[len(u) :]
            out[k, h] = p[: len(u)]
    return out

def fit_diverse_root(root, rule):
    """Write risks in the template's order, with exactly the original Version 4 trial route."""
    root = Path(root)
    template, tiers = fit_stack_root(root, "reliable")
    d = pd.read_csv(root / "train.csv", dtype={ID: str}).set_index(ID)
    test = pd.read_csv(root / "test.csv", dtype={ID: str}).set_index(ID)
    reg = test.index[test.STUDYTYPE == 2]
    result = None
    if len(reg):
        X, S = arrays_of_prediction(root, d.index, reg)
        i = np.arange(len(d))
        j = len(d) + np.arange(len(reg))
        t, e = d[TARGET].to_numpy(float).T
        if "lower" not in tiers:
            tiers["lower"] = lower_registry_from_train(root, d, t, e, tiers["fold"])
        views = combined_views(root, d.index, reg)
        result = vote_tiers(X, S, views, i, j, t, e, tiers)
        if rule not in result["risks"]:
            raise ValueError("Unknown portable rule")
        mask = template[ID].isin(reg)
        assert mask.sum() == len(reg)
        template.loc[mask, "prediction"] = template.loc[mask, ID].map(
            pd.Series(result["risks"][rule], index=reg)
        )
    assert template[ID].is_unique and np.isfinite(template.prediction).all()
    return template, result

def states_by_person(S):
    records = {k: [] for k in S["Main"].index}
    for typ, (file, lo, hi) in enumerate(
        [
            ("PriorMED", "PTMEDSTARTDAY", "PTMEDENDDAY"),
            ("PriorRAD", "RADIOSTARTDAY", "RADIOENDDAY"),
            ("PriorSUR", "SURGERYDAY", "SURGERYDAY"),
        ]
    ):
        d = S[file]
        for k, a, b in zip(d.index, d[lo], d[hi]):
            if np.isfinite(a + b) and a <= b:
                records[k].append((float(a), float(b), typ))
    sequences = []
    for k in S["Main"].index:
        episodes = merge_courses(records[k])
        sequences.append(tuple(sum(2**h for h in set(items)) for a, b, items in episodes))
    return sequences

def state_matrix(soft):
    if not soft:
        return np.eye(7)
    X = np.asarray([[float(bool(g & 2**k)) for k in range(3)] for g in range(1, 8)])
    return X / np.linalg.norm(X, axis=1, keepdims=True)

def unit_length(vec):
    d = np.linalg.norm(vec)
    return vec / max(d, 1.0e-12)

def recurrence(states, matrix, check=False):
    """Prefix sums of previous terminal vectors decay once per skipped episode."""
    p = matrix.shape[1]
    r = matrix[np.asarray(states, int) - 1]
    result = [np.zeros(p**k) for k in [1, 2, 3]]
    running = [x.copy() for x in result[:2]]
    for x in r:
        current = [x, np.outer(running[0], x).ravel(), np.outer(running[1], x).ravel()]
        for h in range(3):
            result[h] += current[h]
        for h in range(2):
            running[h] = 0.5 * running[h] + current[h]
    if check:
        for size in (1, 2, 3):
            y = np.zeros(p**size)
            for pos in combinations(range(len(r)), size):
                term = r[pos[0]]
                for s in pos[1:]:
                    term = np.kron(term, r[s])
                y += (0.5 ** (pos[-1] - pos[0] + 1 - size)) * term
            np.testing.assert_allclose(result[size - 1], y, atol=1.0e-12, rtol=0.0)
    return unit_length(np.concatenate([unit_length(x) for x in result]))

def calibrate_map(x, n):
    Z = x - x[:n].mean(axis=0)
    active = np.sum(np.square(Z[:n]), axis=0) > 1.0e-12
    if not active.any():
        return np.zeros((len(x), 1))
    A = np.ascontiguousarray(Z[:, active])
    return A / np.sqrt(np.sum(A[:n] ** 2) / n)

def local_loss(t, e, f, y):
    i, j = training_pairs(t, e, f)
    n = len(t)
    gap = y[i] - y[j]
    w = np.exp(-0.5 * (gap / 0.6) ** 2)
    w /= w.sum()

    def loss(offset, tree=False):
        z = gap + offset[i] - offset[j]
        p = expit(-z)
        u = w * p
        g = np.bincount(j, u, minlength=n) - np.bincount(i, u, minlength=n)
        if tree:
            a = u * (1.0 - p)
            h = np.bincount(i, a, minlength=n) + np.bincount(j, a, minlength=n)
            return n * g, np.maximum(1.0e-10, n * h)
        return w.dot(np.logaddexp(-z, 0.0)), g

    return loss

def mark_shift(V, n, loss, check=False):
    a = V[:n]
    b = V[n:]

    def fn(beta):
        value, g = loss(a.dot(beta))
        return value + 0.0225 * np.dot(beta, beta), a.T.dot(g) + 0.045 * beta

    init = np.zeros(a.shape[1])
    if check:
        finite_difference(fn, init)
    m = minimize(
        fn,
        init,
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1.0e-13, gtol=1.0e-7, maxiter=180, maxls=45),
    )
    assert m.success and np.max(np.abs(m.jac)) < 2.0e-6
    return b.dot(m.x)

def shared_sequences(S):
    """For groups of one, two or three episodes, let partially overlapping treatment types match."""
    states = states_by_person(S)
    encoding = state_matrix(True)
    rows = [recurrence(r, encoding) for r in states]
    return pd.DataFrame(np.vstack(rows), index=S["Main"].index)

def sequence_change(views, i, j, t, e, f, old, scale, trace, check=False):
    """Adjust both the regularized regression and the within-fold pair ranking."""
    n = len(i)
    V = calibrate_map(views[np.r_[i, j]], n)
    U = V[:n]
    gram = trace["gram"]
    assert gram.shape == (len(i) + len(j), len(i))
    plus = gram + 16.0 * V.dot(U.T)
    coef = solve(plus[:n] + trace["noise"], trace["response"], assume_a="pos")
    early = trace["multiplier"] * (plus[n:].dot(coef) - trace["baseline"])
    loss = local_loss(t, e, f, old)
    late = 0.5 * mark_shift(V, n, loss, check) / scale
    return 0.25 * scale * (early + late)

def episode_chance(t, e, f, anchor, check=False):
    """Breslow baseline at day 365 with a risk centered on cross-fitted training scores."""
    values = []
    counts = []
    for group in np.unique(f):
        j = np.flatnonzero(f == group)
        u = j[np.argsort(-t[j], kind="stable")]
        last = np.searchsorted(-t[u], -t[u], side="right") - 1
        den = np.cumsum(np.exp(anchor[u]))[last]
        v = float(np.sum(e[u] * (t[u] <= 365.0) / den))
        if check:
            naive = sum(
                1.0 / np.sum(np.exp(anchor[j[t[j] >= t[k]]])) for k in j if e[k] and t[k] <= 365.0
            )
            np.testing.assert_allclose(v, naive, atol=1.0e-12, rtol=0.0)
        values.append(v)
        counts.append(len(j))
    H = float(np.average(values, weights=counts))
    assert np.isfinite(H) and H > 0.0
    return H

def trained_sequence(X, i, j, t, e, f, oo, score, med, episode, trace, check=False):
    """Use only the fitted reference, observed histories and inner rankings."""
    assert not len(np.intersect1d(i, j))
    assert np.array_equal(i, trace["i"]) and np.array_equal(j, trace["j"])
    cox, _ = odds_objective(t, e, f)
    ctr, s = rescale_scores(oo[:, None], cox)
    scale = float(s[0])
    train = (oo - ctr[0]) * scale
    query = (score - ctr[0]) * scale
    H = episode_chance(t, e, f, train, check)

    def chance(v):
        return np.exp(-2.0 * H * np.exp(np.clip(v, -30.0, 30.0)))

    late = np.minimum(1.5, chance(query) / chance(train).mean())
    active = np.linalg.norm(X[j], axis=1) > 0.0
    focused = query + late * ((episode - score) * scale + 0.5 * (med - score) * scale)
    fallback = np.where(active, focused, query)
    shift = sequence_change(X, i, j, t, e, f, train, scale, trace, check)
    risk = fallback + active * shift
    assert np.isfinite(risk).all()
    np.testing.assert_array_equal(risk[~active], query[~active])
    return risk

RULES = ("linear", "soft", "family", "scales")

BASE_RULE = "seq_plus_shared"

def vote_basis(X, group_sizes, valid, rule):
    """X holds the differences of the anchor and all other calibrated model predictions."""
    d = X[:, [0]]
    x = X[:, 1:]

    def vote(width):
        y = np.tanh(x / width)
        u = np.tanh(d / width)
        if rule != "family":
            return y - u
        z = y - u
        offset = 0
        for n in group_sizes:
            g = slice(offset, offset + n)
            v = valid[g]
            if np.any(v):
                z[:, g] *= np.abs(y[:, g][:, v].mean(1, keepdims=True))
            offset += n
        return z

    divisor = np.sqrt(np.repeat(group_sizes, group_sizes))
    if rule == "linear":
        return ((x - d) * valid) / divisor
    if rule in ("soft", "family"):
        return (vote(0.35) * valid) / divisor
    assert rule == "scales"
    return np.hstack([(vote(w) * valid) / divisor for w in (0.15, 0.9)]) / np.sqrt(2.0)

def optimize(V, gap, weight, check=False):
    def loss(beta):
        score = gap + V.dot(beta)
        p = weight * expit(-score)
        return (
            float(weight.dot(np.logaddexp(-score, 0.0)) + 0.01 * beta.dot(beta)),
            -V.T.dot(p) + 0.02 * beta,
        )

    initial = np.zeros(V.shape[1])
    if check:
        finite_difference(loss, initial)
    res = minimize(
        loss,
        initial,
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1.0e-13, gtol=1.0e-7, maxiter=180, maxls=55),
    )
    assert res.success and np.max(np.abs(res.jac)) < 2.0e-6, res.message
    assert res.fun <= loss(initial)[0] + 1.0e-11
    return res.x, float(np.max(np.abs(res.jac)))

def apply(A, B, sizes, active, coefficients, check=False):
    values = {k: np.full(len(B), np.nan) for k in RULES}
    K = coefficients["linear"]
    values["linear"] = B[:, 0] + vote_basis(B, sizes, active, "linear").dot(K)
    for start in range(0, len(B), 15):
        block = slice(start, min(len(B), start + 15))
        D = (B[block, None, :] - A[None, :, :]).reshape(-1, A.shape[1])
        if check:
            w = np.arange(min(len(D), 151))
            p, q = w // len(A), w % len(A)
            np.testing.assert_array_equal(D[w], B[block][p] - A[q])
            linear = A[:, 0] + vote_basis(A, sizes, active, "linear").dot(K)
            np.testing.assert_allclose(
                values["linear"][block][p] - linear[q],
                D[w, 0] + vote_basis(D[w], sizes, active, "linear").dot(K),
                atol=2.0e-12,
                rtol=0.0,
            )
        for k in RULES[1:]:
            beta = coefficients[k]
            margin = D[:, 0] + vote_basis(D, sizes, active, k).dot(beta)
            pwin = expit(margin)
            if check:
                inv = -D[w]
                pback = expit(inv[:, 0] + vote_basis(inv, sizes, active, k).dot(beta))
                np.testing.assert_allclose(pwin[w] + pback, 1.0, atol=2.0e-12, rtol=0.0)
            values[k][block] = pwin.reshape(-1, len(A)).mean(1)
    if check:
        short = np.array([len(B) - 1, 0])
        probe = apply(A, B[short], sizes, active, coefficients)
        for k in RULES:
            np.testing.assert_allclose(values[k][short], probe[k], atol=1.0e-12, rtol=0.0)
        control = expit(B[:, [0]] - A[:, 0]).mean(1)
        np.testing.assert_array_equal(np.argsort(control), np.argsort(B[:, 0]))
    assert np.isfinite(list(values.values())).all()
    return values

def vote_stack(t, e, f, z, q, full=False, check=False):
    groups = FAMILY_FULL if full else FAMILY_PORT
    sizes = tuple(map(len, groups))
    names = (BASE_RULE,) + sum(groups, ())
    assert len(set(names)) == len(names) == 31 + 2 * full
    cox, _ = odds_objective(t, e, f)
    X, Y = [np.column_stack([row[k] for k in names]) for row in (z, q)]
    assert len(X) == len(t) == len(e) == len(f) and len(np.unique(f)) == 4
    A, B, scale = transform_both(X, Y, cox)
    active = scale[1:] > 0.0
    assert scale[0] > 0.0
    a, b = training_pairs(t, e, f)
    differences = A[a] - A[b]
    d = differences[:, 0]
    weight = np.exp(-0.5 * (d / 0.60) ** 2)
    weight /= weight.sum()
    coeffs = {}
    details = {}
    for k in RULES:
        V = vote_basis(differences, sizes, active, k)
        if check:
            pick = np.arange(len(V))[::57]
            np.testing.assert_allclose(
                V[pick], -vote_basis(-differences[pick], sizes, active, k), rtol=0.0, atol=2.0e-12
            )
        if k == "scales":
            # Share one signed coefficient across all five transformed deviations at
            # each width. Normalize the projected columns to keep the penalty intact.
            assert not full and sizes == (5, 2, 5, 18)
            width = len(names) - 1
            g0 = sum(sizes[:2])
            n = sizes[2]
            blocks = np.array([g0 + np.arange(n), width + g0 + np.arange(n)])
            keep = np.setdiff1d(np.arange(2 * width), blocks.ravel())
            u = np.column_stack([V[:, keep], V[:, blocks].sum(axis=2) / np.sqrt(n)])
            w, error = optimize(u, d, weight, check)
            beta = np.zeros(2 * width)
            beta[keep] = w[:-2]
            beta[blocks] = w[-2:, None] / np.sqrt(n)
            np.testing.assert_allclose(beta.dot(beta), w.dot(w), atol=2.e-12, rtol=0.)
            np.testing.assert_allclose(V.dot(beta), u.dot(w), atol=2.e-12, rtol=0.)
        else:
            beta, error = optimize(V, d, weight, check)
        names1 = (
            names[1:]
            if k != "scales"
            else tuple(typ + n for typ in ["tight_", "broad_"] for n in names[1:])
        )
        assert len(beta) == len(names1)
        coeffs[k] = beta
        details[k] = dict(
            max_grad=error,
            norm=float(np.linalg.norm(beta)),
            active=int(active.sum()),
            pairs=len(a),
            weights=dict(zip(names1, beta.tolist())),
        )
    return apply(A, B, sizes, active, coeffs, check), details

def combined_views(root, index, reg):
    s = shared_sequences(early_tables(root, "train"))
    y = shared_sequences(early_tables(root, "test"))
    assert index.equals(s.index) and s.shape[1] == y.shape[1] == 39
    return np.vstack([s.to_numpy(float), y.loc[reg].to_numpy(float)])

def vote_tiers(X, S, views, i, j, t, e, tiers, check=False, posterior=None):
    """Reconstruct every inner risk using the exact same patient exclusions."""
    result = fit_diverse_tiers(X, S, i, j, t, e, tiers, check)
    f = tiers["fold"]
    lower = tiers["lower"]
    z = result["inner"]
    q = result["models"]
    assert np.array_equal(np.linalg.norm(views, axis=1) > 0.0, S["episode"][:, 0] > 0.0)
    assert len(views) == len(S["episode"])
    risk = np.full(len(i), np.nan)
    for h in range(4):
        u, v = np.flatnonzero(f != h), np.flatnonzero(f == h)
        ff = np.unique(f[u], return_inverse=True)[1]
        old = np.full(len(i), np.nan)
        for k in range(4):
            if k != h:
                old[f == k] = lower[h, k]
        assert np.isfinite(old[u]).all() and np.isnan(old[v]).all()
        risk[v] = trained_sequence(
            views,
            i[u],
            i[v],
            t[u],
            e[u],
            ff,
            old[u],
            z["complete"][v],
            z["medication"][v],
            z["f_episode_pair"][v],
            tiers["traces"][h],
            check and h == 0,
        )
    assert np.isfinite(risk).all()
    z[BASE_RULE] = risk
    q[BASE_RULE] = trained_sequence(
        views,
        i,
        j,
        t,
        e,
        f,
        z["complete"],
        q["complete"],
        q["medication"],
        q["f_episode_pair"],
        tiers["traces"][4],
        check,
    )
    if posterior is not None:
        for inputs, extra in zip([z, q], posterior):
            for k in FULL[7:]:
                inputs[k] = extra[k]
    full = posterior is not None
    names = (BASE_RULE,) + sum(FAMILY_FULL if full else FAMILY_PORT, ())
    z = {k: z[k] for k in names}
    q = {k: q[k] for k in names}
    values, weights = vote_stack(t, e, f, z, q, full, check)
    values["shared"] = values.pop("scales")
    weights["shared"] = weights.pop("scales")
    prefix = "vote31_"
    return dict(
        models=q, inner=z, risks={prefix + k: v for k, v in values.items()}, weights=weights
    )

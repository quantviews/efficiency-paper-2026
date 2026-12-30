#!/usr/bin/env python3
"""Воспроизведение таблиц статьи из опубликованных данных.

Скрипт самодостаточен: ему нужны только numpy и pandas и каталог `data/` рядом
с ним. Кода исследовательского пакета он не использует - это независимая
реализация статистической части, и совпадение чисел поэтому что-то значит.

    python replicate.py             # таблицы статьи
    python replicate.py --check     # сверка с опубликованными значениями
    python replicate.py --example   # расчёт показателей из снимков книги
    python replicate.py --figures   # + рисунки (нужен matplotlib)

Что воспроизводится и что нет
-----------------------------
Панель `panel_5s.csv` - это показатели, уже посчитанные по журналу заявок:
одна строка на тикер-день. Скрипт воспроизводит средние
по периодам, разности «до/после», доверительные интервалы блочным бутстрапом
по датам, регрессии с фиксированными эффектами бумаг, разбивку по группам
ликвидности и секторам, тренд внутри пост-периода, торговую проверку.

Чего он НЕ проверяет на реальных данных: сам расчёт показателей из книги
заявок. Исходный журнал заявок Московской биржи распространять нельзя. Чтобы
этот шаг не оставался словами, `--example` считает те же показатели из
`data/example_snapshots.csv` - синтетического дня с заданными свойствами,
в том же формате полей, что и настоящие снимки.

Доверительные интервалы
-----------------------
Начальное значение генератора фиксировано для каждой оценки. Для разностей
средних даты отбираются отдельно в двух периодах. В разделе 7.3 длина
циклического блока меняется от одной даты до пяти. Точечные оценки сверяются
после округления, p-значения и пороги эквивалентности - с допуском.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

SEED = 12345
BOOT = 4000
#: периоды в хронологическом порядке; первое полугодие 2022 в выборку не входит
ORDER = ["2021", "2022-H2", "2023", "2024", "2025"]
PRE = "2021"
POST = ["2023", "2024", "2025"]

#: |VR(q) − 1|: расстояние до случайного блуждания, в обе стороны одинаково
ABS1 = lambda v: np.abs(v - 1.0)


# --------------------------------------------------------------------------
# данные
# --------------------------------------------------------------------------

def load(name: str) -> pd.DataFrame:
    p = DATA / f"{name}.csv"
    if not p.exists():
        raise SystemExit(f"нет файла {p}")
    df = pd.read_csv(p)
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def universe() -> pd.DataFrame:
    """Универсум с рангом ликвидности, группой и сектором."""
    return load("universe")


def attach(panel: pd.DataFrame, uni: pd.DataFrame) -> pd.DataFrame:
    return panel.merge(uni[["ticker", "tier", "sector"]], on="ticker", how="left")


# --------------------------------------------------------------------------
# статистика
# --------------------------------------------------------------------------

def _by_date(df: pd.DataFrame, key: str, tr=None):
    """Суммы и размеры метрики по датам - основа блочного бутстрапа.

    Ресемплятся ДАТЫ целиком, а не отдельные тикер-дни: наблюдения одного дня
    несут общий рыночный шок, и ресемплинг строк давал бы слишком узкие
    интервалы. В основной выборке 120 дат при 6 434 строках.
    """
    v = pd.to_numeric(df[key], errors="coerce")
    ok = np.isfinite(v)
    v, d = v[ok].to_numpy(float), df.loc[ok, "date"].to_numpy()
    if tr is not None:
        v = tr(v)
    order = np.argsort(d, kind="stable")
    v, d = v[order], d[order]
    _, start = np.unique(d, return_index=True)
    sums = np.add.reduceat(v, start) if v.size else np.array([])
    cnts = np.diff(np.append(start, v.size)).astype(float) if v.size else np.array([])
    return sums, cnts, v


def boot_mean_ci(df: pd.DataFrame, key: str, tr=None, b: int = BOOT):
    """Среднее и 95%-интервал блочным бутстрапом по датам."""
    sums, cnts, allv = _by_date(df, key, tr)
    if allv.size < 3 or sums.size < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, sums.size, (b, sums.size))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(allv.mean()), float(lo), float(hi)


def _draw_dates(rng, n: int, b: int, block: int):
    """Блоки из последовательных дат с переходом от конца периода к началу."""
    if block < 1:
        raise ValueError("Длина блока должна быть положительной")
    starts = rng.integers(0, n, size=(b, (n + block - 1) // block))
    if block == 1:
        return starts
    return ((starts[..., None] + np.arange(block)) % n).reshape(b, -1)[:, :n]


def boot_diff(pre: pd.DataFrame, post: pd.DataFrame, key: str, tr=None, b: int = BOOT,
              block: int = 1):
    """Разность средних (post − pre), 95%-интервал и двусторонний p.

    p ограничен снизу величиной 1/(B+1): бутстрап не может дать «ноль».
    """
    sa, ca, va = _by_date(pre, key, tr)
    sb, cb, vb = _by_date(post, key, tr)
    if min(va.size, vb.size, sa.size, sb.size) < 3:
        return float("nan"), (float("nan"), float("nan")), float("nan")
    rng = np.random.default_rng(SEED)
    ia = _draw_dates(rng, sa.size, b, block)
    ib = _draw_dates(rng, sb.size, b, block)
    da = sb[ib].sum(1) / cb[ib].sum(1) - sa[ia].sum(1) / ca[ia].sum(1)
    lo, hi = np.percentile(da, [2.5, 97.5])
    p = max(2 * min((da > 0).mean(), (da < 0).mean()), 1.0 / (b + 1))
    return float(vb.mean() - va.mean()), (float(lo), float(hi)), float(min(p, 1.0))


def _design(df: pd.DataFrame, key: str, tr, with_vol: bool):
    """Матрица плана для `metric ~ post + C(ticker) [+ волатильность]`.

    Переходное полугодие 2022-H2 исключается: иначе оно попало бы в базу
    (post = 0) вместе с 2021 годом, и коэффициент сравнивал бы пост-период
    с «2021 плюс кризис», а не с 2021 годом, как сырая разность.
    """
    d = df[df["period"] != "2022-H2"].copy()
    y = pd.to_numeric(d[key], errors="coerce")
    ok = np.isfinite(y)
    if with_vol:
        ok &= np.isfinite(pd.to_numeric(d["realized_vol_bps"], errors="coerce"))
    d, y = d[ok], y[ok].to_numpy(float)
    if tr is not None:
        y = tr(y)
    dummies = pd.get_dummies(d["ticker"], dtype=float)
    cols = [(d["period"] != PRE).astype(float).rename("post"), dummies]
    if with_vol:
        cols.append(pd.to_numeric(d["realized_vol_bps"], errors="coerce").astype(float))
    x = pd.concat(cols, axis=1).to_numpy(float)
    return y, x, d["date"].to_numpy()


def _post_draws(y, x, dates, with_vol, b):
    """В каждой реплике заново центрируем переменные внутри бумаги.

    Вместо копирования тысяч строк на каждом шаге используем кратности дат.
    В отличие от однократного вычитания средних до бутстрапа это сохраняет
    оценку регрессии с отдельной константой для каждой бумаги в каждой реплике.
    """
    _, day = np.unique(dates, return_inverse=True)
    day = day.ravel()
    nd = int(day.max()) + 1
    dummy = x[:, 1:-1] if with_vol else x[:, 1:]
    nt = dummy.shape[1]
    cell = day * nt + dummy.argmax(axis=1)
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, nd, (b, nd))
    weights = np.zeros((b, nd))
    np.add.at(weights, (np.arange(b)[:, None], sample), 1)

    def totals(v):
        return weights @ np.bincount(cell, weights=v, minlength=nd * nt).reshape(nd, nt)

    count = totals(None)
    count[count == 0] = 1  # отсутствующая бумага даёт нулевой вклад
    post = x[:, 0]
    ps, ys = totals(post), totals(y)

    def centered(a, z, sa, sz):
        return weights @ np.bincount(day, weights=a * z) - (sa * sz / count).sum(axis=1)

    pp = centered(post, post, ps, ps)
    py = centered(post, y, ps, ys)
    valid = pp > 1e-10
    if with_vol:
        vol = x[:, -1]
        vs = totals(vol)
        vv = centered(vol, vol, vs, vs)
        pv = centered(post, vol, ps, vs)
        vy = centered(vol, y, vs, ys)
        denom = pp * vv - pv ** 2
        valid &= denom > 1e-10 * np.maximum(pp * vv, 1)
        num = py * vv - pv * vy
    else:
        num, denom = py, pp
    out = np.divide(num, denom, where=valid, out=np.zeros(b))
    # В вырожденных репликах берём решение минимальной нормы исходной модели.
    for i in np.flatnonzero(~valid):
        idx = np.repeat(np.arange(len(y)), weights[i, day].astype(int))
        out[i] = np.linalg.lstsq(x[idx], y[idx], rcond=None)[0][0]
    return out


def fe_post(df: pd.DataFrame, key: str, tr=None, with_vol: bool = False, b: int = BOOT):
    """Коэффициент при post и его интервал; бутстрап ресемплит даты целиком."""
    y, x, dates = _design(df, key, tr, with_vol)
    if y.size < 10 or len(set(dates)) < 3:
        return float("nan"), (float("nan"), float("nan")), float("nan")
    beta = float(np.linalg.lstsq(x, y, rcond=None)[0][0])
    coefs = _post_draws(y, x, dates, with_vol, b)
    coefs = coefs[np.isfinite(coefs)]
    if coefs.size < 10:
        return beta, (float("nan"), float("nan")), float("nan")
    lo, hi = np.percentile(coefs, [2.5, 97.5])
    p = max(2 * min((coefs > 0).mean(), (coefs < 0).mean()), 1.0 / (b + 1))
    return beta, (float(lo), float(hi)), float(min(p, 1.0))


def trend_slope(df: pd.DataFrame, key: str, tr=None, b: int = BOOT):
    """Наклон по годам пост-периода (2023 = 0, 2024 = 1, 2025 = 2)."""
    xmap = {"2023": 0.0, "2024": 1.0, "2025": 2.0}
    d = df[df["period"].isin(xmap)].copy()
    y = pd.to_numeric(d[key], errors="coerce")
    ok = np.isfinite(y)
    d, y = d[ok], y[ok].to_numpy(float)
    if tr is not None:
        y = tr(y)
    x = d["period"].map(xmap).to_numpy(float)
    dates = d["date"].to_numpy()
    if y.size < 10:
        return float("nan"), (float("nan"), float("nan")), float("nan")

    def fit(yy, xx):
        return np.linalg.lstsq(np.vstack([xx, np.ones_like(xx)]).T, yy, rcond=None)[0][0]

    uniq = np.unique(dates)
    groups = [np.flatnonzero(dates == u) for u in uniq]
    rng = np.random.default_rng(SEED)
    sl = np.empty(b)
    for i in range(b):
        sel = np.concatenate([groups[j] for j in rng.integers(0, uniq.size, uniq.size)])
        sl[i] = fit(y[sel], x[sel])
    lo, hi = np.percentile(sl, [2.5, 97.5])
    p = max(2 * min((sl > 0).mean(), (sl < 0).mean()), 1.0 / (b + 1))
    return float(fit(y, x)), (float(lo), float(hi)), float(min(p, 1.0))


# --------------------------------------------------------------------------
# тесты структурного сдвига
# --------------------------------------------------------------------------

def monthly(df: pd.DataFrame, key: str, tr=None):
    """Месячный ряд среднего значения метрики: (год, месяц) -> среднее."""
    d = df.copy()
    v = pd.to_numeric(d[key], errors="coerce")
    ok = np.isfinite(v)
    d, v = d[ok], v[ok].to_numpy(float)
    if tr is not None:
        v = tr(v)
    d = d.assign(_v=v, _ym=[(x.year, x.month) for x in d["date"]])
    g = d.groupby("_ym")["_v"].mean().sort_index()
    return list(g.index), g.to_numpy(float)


def qlr(ys: np.ndarray, trim: float = 0.15) -> tuple[float, int]:
    """sup-Wald (Andrews, 1993) для сдвига среднего в неизвестной точке.

    Нулевая гипотеза - разрыва НЕТ. Возвращает максимум статистики и индекс,
    на котором он достигнут.
    """
    n = ys.size
    lo, hi = int(n * trim), int(n * (1 - trim))
    best, at = -np.inf, -1
    for k in range(max(lo, 2), min(hi, n - 2)):
        a, b_ = ys[:k], ys[k:]
        s2 = ((a - a.mean()) ** 2).sum() + ((b_ - b_.mean()) ** 2).sum()
        s2 /= max(n - 2, 1)
        if s2 <= 0:
            continue
        f = (a.mean() - b_.mean()) ** 2 / (s2 * (1 / a.size + 1 / b_.size))
        if f > best:
            best, at = f, k
    return float(best), at


def bai_perron(ys: np.ndarray, kmax: int = 3, min_seg: int = 6):
    """Число и положение разрывов среднего: динамическое программирование + BIC."""
    n = ys.size
    cs, cs2 = np.concatenate([[0], np.cumsum(ys)]), np.concatenate([[0], np.cumsum(ys ** 2)])

    def rss(i: int, j: int) -> float:
        m = j - i
        if m <= 0:
            return np.inf
        s, s2 = cs[j] - cs[i], cs2[j] - cs2[i]
        return float(s2 - s * s / m)

    best_k, best_bic, best_brk = 0, np.inf, []
    for k in range(kmax + 1):
        # dp[k][j] - минимальная RSS для первых j точек при k разрывах
        dp = np.full((k + 1, n + 1), np.inf)
        arg = np.zeros((k + 1, n + 1), int)
        for j in range(min_seg, n + 1):
            dp[0, j] = rss(0, j)
        for m in range(1, k + 1):
            for j in range(min_seg * (m + 1), n + 1):
                for i in range(min_seg * m, j - min_seg + 1):
                    val = dp[m - 1, i] + rss(i, j)
                    if val < dp[m, j]:
                        dp[m, j], arg[m, j] = val, i
        r = dp[k, n]
        if not np.isfinite(r) or r <= 0:
            continue
        bic = n * np.log(r / n) + (2 * k + 1) * np.log(n)
        if bic < best_bic:
            brk, j = [], n
            for m in range(k, 0, -1):
                j = arg[m, j]
                brk.append(j)
            best_k, best_bic, best_brk = k, bic, sorted(brk)
    return best_k, best_brk


# --------------------------------------------------------------------------
# таблицы
# --------------------------------------------------------------------------

METRICS = [
    ("vr5_mid", "|VR(5)−1| средняя котировка", 3, ABS1),
    ("vr30_mid", "|VR(30)−1| средняя котировка", 3, ABS1),
    ("ac1_mid", "автокорр r(средняя котировка)", 4, None),
    ("ac1_trade", "автокорр r(цена сделки)", 4, None),
    ("quoted_spread_bps", "котируемый спред, б.п.", 2, None),
    ("roll_spread_bps", "Roll-спред, б.п.", 2, None),
    ("ofi_r2_60s", "OFI R² (60 с)", 4, None),
    ("realized_vol_bps", "реализ. волатильность, б.п.", 0, None),
    ("vr5", "|VR(5)−1| микроцена", 3, ABS1),
]


def _f(x: float, nd: int) -> str:
    return "н/д" if not np.isfinite(x) else f"{x:.{nd}f}"


def _p(p: float) -> str:
    return "н/д" if not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"= {p:.3f}")


def table_periods(df: pd.DataFrame) -> str:
    periods = [p for p in ORDER if (df["period"] == p).any()]
    out = ["", "Таблица 3. Средние по периодам (сетка 5 с)", ""]
    out.append("метрика".ljust(34) + "".join(p.rjust(14) for p in periods))
    for key, label, nd, tr in METRICS:
        cells = []
        for p in periods:
            m, _, _ = boot_mean_ci(df[df["period"] == p], key, tr)
            cells.append(_f(m, nd).rjust(14))
        out.append(label.ljust(34) + "".join(cells))
    z = [np.abs(pd.to_numeric(df.loc[df["period"] == p, "vr5_z"], errors="coerce")) > 1.96
         for p in periods]
    out.append("доля дней |z(VR5)|>1,96".ljust(34)
               + "".join(f"{v.mean()*100:.0f}%".rjust(14) for v in z))
    return "\n".join(out)


def table_prepost(df: pd.DataFrame) -> str:
    pre = df[df["period"] == PRE]
    post = df[df["period"].isin(POST)]
    out = ["", "Разности: 2021 против 2023-2025 (пул; разделы 6.1-6.4)", "",
           "метрика".ljust(34) + "Δ".rjust(10) + "95%-интервал".rjust(24) + "  p"]
    for key, label, nd, tr in METRICS:
        est, (lo, hi), p = boot_diff(pre, post, key, tr)
        out.append(label.ljust(34) + f"{est:+.4f}".rjust(10)
                   + f"[{lo:+.4f}; {hi:+.4f}]".rjust(24) + "  p " + _p(p))
    return "\n".join(out)


def table_fe(df: pd.DataFrame) -> str:
    out = ["", "Коэффициент post в модели (6) с контролем волатильности", "",
           "метрика".ljust(34) + "post (6)".rjust(10) + "95%-интервал".rjust(24)
           + "  p".ljust(12) + "без волат.".rjust(14)]
    for key, label, tr in [("vr5_mid", "|VR(5)−1| средняя котировка", ABS1),
                           ("vr5", "|VR(5)−1| микроцена", ABS1),
                           ("vr30_mid", "|VR(30)−1| средняя котировка", ABS1),
                           ("quoted_spread_bps", "котируемый спред", None),
                           ("ofi_r2_60s", "OFI R² (60 с)", None)]:
        b0, _, _ = fe_post(df, key, tr, with_vol=False)
        b1, (lo, hi), p1 = fe_post(df, key, tr, with_vol=True)
        out.append(label.ljust(34) + f"{b1:+.4f}".rjust(10)
                   + f"[{lo:+.4f}; {hi:+.4f}]".rjust(24)
                   + ("  p " + _p(p1)).ljust(12) + f"{b0:+.4f}".rjust(14))
    return "\n".join(out)


def block_results(df):
    pre, post = _base_post(df, (PRE,))
    for block in range(1, 6):
        for key, tag in (("vr5_mid", "mid"), ("vr5", "micro")):
            _, (lo, hi), p = boot_diff(pre, post, key, ABS1, block=block)
            yield block, tag, lo, hi, p


def table_blocks(df):
    lines = ["", "Раздел 7.3. Циклический бутстрап по датам, Δ|VR(5)−1|",
             "Длина блока, цена, 95%-ный интервал, p"]
    for block, tag, lo, hi, p in block_results(df):
        lines.append(f"{block} {tag:6} [{lo:+.4f}, {hi:+.4f}]  p {_p(p)}")
    return "\n".join(lines)


def table_tiers(df: pd.DataFrame) -> str:
    out = ["", "Таблица 7. Группы ликвидности", "",
           "группа".ljust(20) + "Δ|VR(5)−1|".rjust(12) + "  p".ljust(12)
           + "FE-post".rjust(10) + "Δ спред".rjust(10) + "Δ OFI R²".rjust(12)]
    for t in df["tier"].dropna().unique():
        d = df[df["tier"] == t]
        pre, post = d[d["period"] == PRE], d[d["period"].isin(POST)]
        dv, _, pv = boot_diff(pre, post, "vr5_mid", ABS1)
        fe, _, _ = fe_post(d, "vr5_mid", ABS1, with_vol=True)
        ds, _, _ = boot_diff(pre, post, "quoted_spread_bps")
        do, _, _ = boot_diff(pre, post, "ofi_r2_60s")
        out.append(f"{t} ({d['ticker'].nunique()})".ljust(20)
                   + f"{dv:+.4f}".rjust(12) + ("  p " + _p(pv)).ljust(12)
                   + f"{fe:+.4f}".rjust(10) + f"{ds:+.2f}".rjust(10)
                   + f"{do:+.5f}".rjust(12))
    return "\n".join(out)


def table_decomposition() -> str:
    d = load("price_variable")
    out = ["", "Таблица 8. Разложение дисперсии приращений микроцены", "",
           "период".rjust(14) + "доля очереди".rjust(14) + "доля средней".rjust(14)
           + "ковариация".rjust(14) + "VR(5) очереди".rjust(16) + "спред, тиков".rjust(14)]
    for p in [x for x in ORDER if (d["period"] == x).any()]:
        s = d[d["period"] == p]
        out.append(p.rjust(14)
                   + _f(s["var_share_queue"].mean(), 3).rjust(14)
                   + _f(s["var_share_mid"].mean(), 3).rjust(14)
                   + _f(s["cov_share"].mean(), 3).rjust(14)
                   + _f(s["vr5_queue"].mean(), 3).rjust(16)
                   + _f(s["spread_ticks"].mean(), 2).rjust(14))
    return "\n".join(out)


def table_net_edge() -> str:
    d = load("net_edge_q15")
    # Столбцы `*_bps` - суммы за день. Чтобы сравнить с издержками round-trip,
    # делим сумму по периоду на общее число сделок: получается величина НА СДЕЛКУ.
    # Простое среднее по тикер-дням дало бы другое число - день с одной сделкой
    # весил бы столько же, сколько день с четырьмя сотнями.
    out = ["", "Таблица 9. Торговая проверка правила по дисбалансу потока заявок",
           "", "на одну сделку, базисные пункты; порог входа 1,5 сигмы", "",
           "период".rjust(14) + "сделок".rjust(10) + "валовая".rjust(12)
           + "издержки".rjust(12) + "нетто".rjust(12)]
    for p in [x for x in ORDER if (d["period"] == x).any()]:
        s = d[d["period"] == p]
        n = s["n_trades"].sum()
        if not n:
            continue
        out.append(p.rjust(14) + f"{int(round(n))}".rjust(10)
                   + _f(s["gross_bps"].sum() / n, 2).rjust(12)
                   + _f(s["cost_bps"].sum() / n, 2).rjust(12)
                   + _f(s["net_bps"].sum() / n, 2).rjust(12))
    return "\n".join(out)


def table_ofi_horizon() -> str:
    d = load("ofi_horizon")
    out = ["", "Таблица 12. OFI R² по горизонтам прогноза", "",
           "горизонт, с".rjust(14) + "2021".rjust(12) + "2024".rjust(12)]
    for _, r in d.iterrows():
        out.append(f"{int(r['horizon_s'])}".rjust(14)
                   + _f(r["ofi_r2_2021"], 4).rjust(12) + _f(r["ofi_r2_2024"], 4).rjust(12))
    return "\n".join(out)


def section_breaks(df: pd.DataFrame) -> str:
    months, ys = monthly(df, "vr5_mid", ABS1)
    f, at = qlr(ys)
    k, brk = bai_perron(ys)
    out = ["", "Раздел 7.3. Тесты структурного сдвига (|VR(5)−1| средней котировки)", "",
           f"месячных наблюдений: {len(months)}",
           f"sup-Wald (Andrews, 1993): {f:.2f}"
           + (f", максимум на {months[at][0]}-{months[at][1]:02d}" if at > 0 else ""),
           f"Bai-Perron (BIC, kmax = 3): разрывов {k}"
           + (", в " + ", ".join(f"{months[i][0]}-{months[i][1]:02d}" for i in brk)
              if brk else "")]
    return "\n".join(out)


# --------------------------------------------------------------------------
# Дополнительные показатели и проверки устойчивости (разделы 6.1, 6.2 и 7.1)
# --------------------------------------------------------------------------
#
# Панель `panel_revision.csv` содержит четыре выборки (столбец `sample`):
# main - основная (те же тикер-дни, что panel_5s, плюс новые поля), mid - дни
# середины месяца, base2020 - второе полугодие 2020 года, linked - склеенные
# ряды переименованных эмитентов. Правила отбора - data/efficiency_revision.yaml.

#: показатели таблицы 10: ключ панели -> (имя в опубликованных значениях, знаков, transform)
REV_KEYS = {"vr5_mid": ("vr5mid", 3, ABS1), "vr30_mid": ("vr30mid", 3, ABS1),
            "vr5": ("vr5", 3, ABS1), "quoted_spread_bps": ("qspread", 2, None),
            "roll_spread_bps": ("roll", 2, None), "ofi_r2_60s": ("ofi60", 4, None)}
TIER_CODE = {"ликвидные": "t1", "средние": "t2", "менее ликвидные": "t3"}


def revision_panel() -> pd.DataFrame | None:
    """Панель проверок с группой ликвидности; у склеенных рядов - из linked_tiers.csv."""
    if not (DATA / "panel_revision.csv").exists():
        return None
    df = load("panel_revision")
    tiers = dict(zip(universe()["ticker"], universe()["tier"]))
    if (DATA / "linked_tiers.csv").exists():
        lk = load("linked_tiers")
        tiers.update(dict(zip(lk["company"], lk["tier"])))
    df["tier"] = df["ticker"].map(tiers)
    return df


def with_linked(main: pd.DataFrame, linked: pd.DataFrame) -> pd.DataFrame:
    """Основная выборка плюс склеенные ряды.

    Компания из универсума со сменой тикера (FIXP -> FIXR) есть и в основной
    выборке: её дни берутся только из склеенного ряда, иначе они вошли бы дважды.
    """
    return pd.concat([main[~main["ticker"].isin(set(linked["ticker"]))], linked])


def _sgn(x: float, nd: int) -> str:
    return "н/д" if not np.isfinite(x) else ("+" if x >= 0 else "−") + _ru(abs(x), nd)


def _interval(bounds, nd: int) -> str:
    lo, hi = bounds
    return f"[{_sgn(lo, nd)}; {_sgn(hi, nd)}]"


def _level(df: pd.DataFrame, key: str, tr=None) -> float:
    v = pd.to_numeric(df[key], errors="coerce").to_numpy(float)
    v = v[np.isfinite(v)]
    return float((tr(v) if tr else v).mean()) if v.size else float("nan")


def _base_post(df: pd.DataFrame, base) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[df["period"].isin(list(base))], df[df["period"].isin(POST)]


def diff_draws(base: pd.DataFrame, post: pd.DataFrame, key: str, tr=None, b: int = BOOT):
    """Как boot_diff, но возвращает реплики и уровень базы - для теста эквивалентности."""
    sa, ca, va = _by_date(base, key, tr)
    sb, cb, vb = _by_date(post, key, tr)
    rng = np.random.default_rng(SEED)
    ia = rng.integers(0, sa.size, (b, sa.size))
    ib = rng.integers(0, sb.size, (b, sb.size))
    draws = sb[ib].sum(1) / cb[ib].sum(1) - sa[ia].sum(1) / ca[ia].sum(1)
    return float(vb.mean() - va.mean()), draws, float(va.mean())


def fe_design(df: pd.DataFrame, key: str, tr, base, with_vol: bool = True):
    """`metric ~ post + C(ticker) + волатильность` для произвольной базы."""
    d = df[df["period"].isin(list(base) + POST)].copy()
    y = pd.to_numeric(d[key], errors="coerce")
    ok = np.isfinite(y)
    if with_vol:
        ok &= np.isfinite(pd.to_numeric(d["realized_vol_bps"], errors="coerce"))
    d, y = d[ok], y[ok].to_numpy(float)
    if tr is not None:
        y = tr(y)
    cols = [d["period"].isin(POST).astype(float).rename("post"),
            pd.get_dummies(d["ticker"], dtype=float)]
    if with_vol:
        cols.append(pd.to_numeric(d["realized_vol_bps"], errors="coerce").astype(float))
    return y, pd.concat(cols, axis=1).to_numpy(float), d["date"].to_numpy()


def fe_draws(df: pd.DataFrame, key: str, tr, base, b: int = BOOT):
    """Коэффициент post, его бутстрап-реплики (даты целиком) и уровень базы."""
    y, x, dates = fe_design(df, key, tr, base)
    beta = float(np.linalg.lstsq(x, y, rcond=None)[0][0])
    coefs = _post_draws(y, x, dates, True, b)
    return beta, coefs, float(y[x[:, 0] == 0].mean())


def delta_min(draws: np.ndarray, level: float) -> float:
    """TOST при 5%: наименьший порог (в долях уровня базы), при котором
    90%-интервал разности лежит внутри ±порог."""
    lo, hi = np.percentile(draws, [5, 95])
    return float(max(-lo, hi) / level)


def _p_of(draws: np.ndarray) -> float:
    b = draws.size
    return float(min(max(2 * min((draws > 0).mean(), (draws < 0).mean()), 1.0 / (b + 1)), 1.0))


def pooled_panel(main, mid):
    """При неполном месяце одни и те же даты могут попасть в обе выборки."""
    return pd.concat([main, mid], ignore_index=True).drop_duplicates(["ticker", "date"])


def revision_numbers(rv: pd.DataFrame, panel_1s: pd.DataFrame | None, fe: bool = True):
    """Величины разделов 6.1, 6.2, 7.1 в формате статьи.

    Возвращает (точные, с допуском): точечные оценки детерминированы и сверяются
    знак в знак; p-значения и δ_min зависят от розыгрышей бутстрапа.
    """
    exact: dict[str, str] = {}
    tol_p: dict[str, float] = {}
    tol_pct: dict[str, float] = {}
    main, mid = rv[rv["sample"] == "main"], rv[rv["sample"] == "mid"]
    b20, linked = rv[rv["sample"] == "base2020"], rv[rv["sample"] == "linked"]

    def raw(df, key, tr, name, nd, base=(PRE,)):
        a, p = _base_post(df, base)
        est, draws, _ = diff_draws(a, p, key, tr)
        exact[name] = _sgn(est, nd)
        tol_p[name + "_p"] = _p_of(draws)

    def t3(df):
        return df[df["tier"] == "менее ликвидные"]

    # 7.1: середина месяца и объединённая выборка
    for key, (s, nd, tr) in REV_KEYS.items():
        raw(mid, key, tr, f"rv_mid_{s}_raw", nd)
    raw(t3(mid), "vr5_mid", ABS1, "rv_mid_vr5mid_t3_raw", 3)
    pool = pooled_panel(main, mid)
    exact["rv_n_pool"] = f"{len(pool):,}".replace(",", " ")
    for key in ("vr5_mid", "vr30_mid", "vr5", "quoted_spread_bps"):
        s, nd, tr = REV_KEYS[key]
        raw(pool, key, tr, f"rv_pool_all_{s}_raw", nd)
    raw(t3(pool), "vr5_mid", ABS1, "rv_pool_t3_vr5mid_raw", 3)
    if fe:
        for sample, name in ((pool, "rv_pool_t3_vr5mid_fe"), (mid, "rv_mid_vr5mid_t3_fe")):
            beta, draws, _ = fe_draws(t3(sample), "vr5_mid", ABS1, (PRE,))
            exact[name] = _sgn(beta, 3)
            tol_p[name + "_p"] = _p_of(draws)

    # 7.1: база 2020-H2 - только бумаги, торговавшиеся в 2020 году
    in2020 = set(b20["ticker"])
    uni = set(universe()["ticker"])
    exact["rv_ab_ntick"] = str(len(uni & in2020))
    exact["rv_ab_dropped"] = ", ".join(sorted(uni - in2020))
    rows = pd.concat([main[main["period"].isin([PRE] + POST)], b20])
    restricted = rows[rows["ticker"].isin(in2020)]
    for base, tag in ((("2020-H2",), "b20"), (("2020-H2", PRE), "b2021")):
        for key, (s, nd, tr) in REV_KEYS.items():
            raw(restricted, key, tr, f"rv_{tag}_{s}_raw", nd, base)
        raw(t3(restricted), "vr5_mid", ABS1, f"rv_{tag}_vr5mid_t3_raw", 3, base)

    # 7.1: объединение рядов по компаниям после замены инструментов
    lk = with_linked(main, linked)
    for key, (s, nd, tr) in REV_KEYS.items():
        raw(lk, key, tr, f"rv_lk_{s}_raw", nd)
    raw(t3(lk), "vr5_mid", ABS1, "rv_lk_vr5mid_t3_raw", 3)

    # 6.1: глубина, мера Амихуда, частота обновлений (таблица 4)
    fmt = {"depth_best_rub": (2, 1e-6), "depth_top5_rub": (1, 1e-6),
           "depth_top10_rub": (1, 1e-6), "depth_10bps_rub": (1, 1e-6),
           "amihud": (2, 1.0), "bbo_chg_per_min": (0, 1.0),
           "bbo_px_chg_per_min": (0, 1.0), "share_steps_bbo_changed": (2, 1.0)}
    for key, (nd, sc) in fmt.items():
        for p in ORDER:
            v = pd.to_numeric(main.loc[main["period"] == p, key], errors="coerce") * sc
            exact[f"rv_m_{key}_{p.replace('-', '')}"] = _ru(float(np.nanmean(v)), nd)
    for key in ("depth_best_rub", "depth_top5_rub", "depth_top10_rub", "depth_10bps_rub", "amihud"):
        v = pd.to_numeric(main[key], errors="coerce")
        pos = main[np.isfinite(v) & (v > 0)]
        a, p = _base_post(pos, (PRE,))
        est, draws, _ = diff_draws(a, p, key, np.log)
        exact[f"rv_log_{key}_raw"] = _sgn(100 * (np.exp(est) - 1), 0) + "%"
        tol_p[f"rv_log_{key}_raw_p"] = _p_of(draws)
    for key, nd in (("amihud", 2), ("bbo_chg_per_min", 0), ("bbo_px_chg_per_min", 0),
                    ("share_steps_bbo_changed", 3)):
        raw(main, key, None, f"rv_c_{key}_all", nd)
        for t, code in TIER_CODE.items():
            raw(main[main["tier"] == t], key, None, f"rv_c_{key}_{code}", nd)

    # разведочное: колебания между годами (состав 2020 года)
    years = pd.concat([main, b20])
    years = years[years["ticker"].isin(in2020)]
    pre_p, all_p = ["2020-H2", PRE], ["2020-H2", PRE, "2022-H2"] + POST
    for key, s, nd, tr, sc in (("vr5_mid", "vr5mid", 3, ABS1, 1.0), ("vr30_mid", "vr30mid", 3, ABS1, 1.0),
                               ("vr5", "vr5", 3, ABS1, 1.0), ("quoted_spread_bps", "qspread", 2, None, 1.0),
                               ("depth_best_rub", "depth", 2, None, 1e-6),
                               ("bbo_chg_per_min", "bbo", 0, None, 1.0)):
        lv = {p: _level(years[years["period"] == p], key, tr) for p in all_p}
        pre = np.array([lv[p] for p in pre_p])
        post = np.array([lv[p] for p in POST])
        sd = np.sqrt((((pre - pre.mean()) ** 2).sum() + ((post - post.mean()) ** 2).sum())
                     / (pre.size + post.size - 2))
        for p in all_p:
            exact[f"rv_y_{s}_{p.replace('-', '')}"] = _ru(lv[p] * sc, nd)
        exact[f"rv_y_{s}_t"] = _sgn((post.mean() - pre.mean()) / (sd * np.sqrt(1 / 2 + 1 / 3)), 1)
        exact[f"rv_y_{s}_sdshare"] = _ru(100 * sd / pre.mean(), 0) + "%"

    # разведочное: группы по годам; глубина у типичной бумаги
    for t, code in TIER_CODE.items():
        for lab, df in (("e", pd.concat([main, b20])), ("m", mid)):
            d = df[df["tier"] == t]
            for p in all_p:
                s = d[d["period"] == p]
                if len(s):
                    exact[f"rv_ty_{code}_{lab}_{p.replace('-', '')}_vr5mid"] = _ru(_level(s, "vr5_mid", ABS1), 3)
                    exact[f"rv_ty_{code}_{lab}_{p.replace('-', '')}_spr"] = _ru(_level(s, "quoted_spread_bps"), 1)
    d = pd.concat([main, b20])
    d = d[pd.to_numeric(d["depth_best_rub"], errors="coerce") > 0]
    g = d.groupby(["ticker", "period"])["depth_best_rub"].median().unstack()
    tier_of = d.drop_duplicates("ticker").set_index("ticker")["tier"]
    for base in ("2020-H2", PRE):
        r = np.log(g[POST].mean(axis=1) / g[base]).dropna()
        for t, code in list(TIER_CODE.items()) + [(None, "all")]:
            rr = r if t is None else r[tier_of.reindex(r.index) == t]
            exact[f"rv_dt_depth_best_rub_{base.replace('-', '')}_{code}"] = (
                _sgn(100 * (np.exp(rr.median()) - 1), 0) + "%")

    # 6.2: границы 90%-ных интервалов и δ_min при двух частотах наблюдения.
    measures = [(main, "vr5_mid", "5"), (main, "vr30_mid", "30")]
    if panel_1s is not None:
        measures.append((panel_1s, "vr25s_mid", "25s"))
    for sample, key, s in measures:
        a, p = _base_post(sample, (PRE,))
        _, draws, lvl = diff_draws(a, p, key, ABS1)
        exact[f"rv_eq{s}_raw_ci90"] = _interval(np.percentile(draws, [5, 95]), 4)
        if s == "5":
            lo, hi = np.percentile(100 * draws / lvl, [5, 95])
            exact["rv_eq5_raw_lo90_pct"] = _sgn(lo, 1) + "%"
            exact["rv_eq5_raw_hi90_pct"] = _sgn(hi, 1) + "%"
        tol_pct[f"rv_eq{s}_raw_dmin"] = 100 * delta_min(draws, lvl)
        if fe:
            _, coefs, lvl = fe_draws(sample, key, ABS1, (PRE,))
            exact[f"rv_eq{s}_fe_ci90"] = _interval(np.percentile(coefs, [5, 95]), 4)
            tol_pct[f"rv_eq{s}_fe_dmin"] = 100 * delta_min(coefs, lvl)
    return exact, tol_p, tol_pct


def table_revision(rv: pd.DataFrame) -> str:
    """Таблица 10: разность «2023-2025 минус база» при другом выборе дней, базы, состава."""
    main, mid = rv[rv["sample"] == "main"], rv[rv["sample"] == "mid"]
    b20, linked = rv[rv["sample"] == "base2020"], rv[rv["sample"] == "linked"]
    rows = pd.concat([main[main["period"].isin([PRE] + POST)], b20])
    restricted = rows[rows["ticker"].isin(set(b20["ticker"]))]
    cols = [("основной", main, (PRE,)), ("середина", mid, (PRE,)),
            ("края+сер.", pooled_panel(main, mid), (PRE,)),
            ("база 2020", restricted, ("2020-H2",)),
            ("2020+2021", restricted, ("2020-H2", PRE)),
            ("склейка", with_linked(main, linked), (PRE,))]
    out = ["", "Таблица 10. Выбор дней, базы и состава (Δ, в скобках p)", "",
           "показатель".ljust(28) + "".join(c[0].rjust(18) for c in cols)]
    for key, (_s, nd, tr) in REV_KEYS.items():
        cells = []
        for _name, df, base in cols:
            a, p = _base_post(df, base)
            est, draws, _ = diff_draws(a, p, key, tr)
            cells.append(f"{est:+.{nd}f} ({_p(_p_of(draws))})".rjust(18))
        out.append(key.ljust(28) + "".join(cells))
    return "\n".join(out)


# --------------------------------------------------------------------------
# ценовое воздействие (раздел 6.1, разведочный расчёт)
# --------------------------------------------------------------------------
#
# `panel_impact.csv` - те же тикер-дни выборок main и base2020: коэффициент β
# одновременной регрессии изменения средней котировки на OFI в рублях (Cont,
# Kukanov, Stoikov, 2014) и внутридневная мера Амихуда. Определение -
# data/efficiency_impact.yaml. Спред, глубина и дневная мера Амихуда берутся
# из panel_revision по тем же тикер-дням.

#: ключ панели -> короткое имя в опубликованных значениях
IMPACT_KEYS = {"quoted_spread_bps": "qspread", "depth_best_rub": "depth",
               "bbo_chg_per_min": "bbo", "amihud": "amihud", "amihud_5m_sum": "amihud5m",
               "beta_ofi": "beta", "beta_ofi_alt": "beta10", "beta_x_depth": "betaxd"}
IMPACT_BOOT_KEYS = ("beta_ofi", "beta_ofi_alt", "amihud_5m_sum", "beta_x_depth")
IMPACT_BASES = ("2021", "2020-H2")


def impact_panel(rv: pd.DataFrame | None) -> pd.DataFrame | None:
    if rv is None or not (DATA / "panel_impact.csv").exists():
        return None
    im = load("panel_impact")
    keys = ["sample", "period", "ticker", "date"]
    cols = keys + ["quoted_spread_bps", "depth_best_rub", "bbo_chg_per_min", "amihud",
                   "realized_vol_bps", "tier"]
    base = rv[rv["sample"].isin(["main", "base2020"])][cols]
    df = im.merge(base, on=keys, how="inner")
    df["beta_x_depth"] = df["beta_ofi"] * df["depth_best_rub"] / 1e6
    return df


def impact_changes(df: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    """По бумагам: ln(среднее медиан 2023-2025 / медиана базы), положительные значения."""
    out: dict[str, dict[str, pd.Series]] = {}
    for key in IMPACT_KEYS:
        d = df[pd.to_numeric(df[key], errors="coerce") > 0]
        g = d.groupby(["ticker", "period"])[key].median().unstack()
        out[key] = {}
        for base in IMPACT_BASES:
            if base not in g or not all(p in g for p in POST):
                continue
            ok = g[POST + [base]].notna().all(axis=1)
            out[key][base] = np.log(g.loc[ok, POST].mean(axis=1) / g.loc[ok, base])
    return out


def impact_numbers(df: pd.DataFrame):
    """Величины таблицы 5 и контрастов раздела 6.1 в формате статьи."""
    exact: dict[str, str] = {}
    tol_p: dict[str, float] = {}
    tier_of = df.groupby("ticker")["tier"].first()
    groups = [(None, "all")] + list(TIER_CODE.items())

    def pct(x: float) -> str:
        return _sgn(100 * (np.exp(x) - 1), 0) + "%"

    for key, ch in impact_changes(df).items():
        for base, r in ch.items():
            b = base.replace("-", "")
            for t, code in groups:
                rr = r if t is None else r[tier_of.reindex(r.index) == t]
                exact[f"im_ch_{IMPACT_KEYS[key]}_{b}_{code}"] = pct(rr.median())
    for key in IMPACT_BOOT_KEYS:
        pos = df[pd.to_numeric(df[key], errors="coerce") > 0]
        for base in IMPACT_BASES:
            b = base.replace("-", "")
            for t, code in groups:
                d = pos if t is None else pos[pos["tier"] == t]
                name = f"im_c_{IMPACT_KEYS[key]}_{b}_{code}"
                a, p = _base_post(d, (base,))
                est, draws, _ = diff_draws(a, p, key, np.log)
                exact[name + "_raw"] = pct(est)
                tol_p[name + "_raw_p"] = _p_of(draws)
                beta, coefs, _ = fe_draws(d, key, np.log, (base,))
                exact[name + "_fe"] = pct(beta)
                tol_p[name + "_fe_p"] = _p_of(coefs)
    return exact, tol_p


def table_impact(df: pd.DataFrame) -> str:
    """Таблица 5: изменение мер по бумагам при двух базах."""
    ch = impact_changes(df)
    tier_of = df.groupby("ticker")["tier"].first()
    out = ["", "Таблица 5. Медиана по бумагам изменения 2023-2025 к базе, %", ""]
    for base in IMPACT_BASES:
        out.append(f"база {base}")
        out.append("показатель".ljust(20) + "".join(c.rjust(18) for c in
                                                     ["все"] + list(TIER_CODE)))
        for key in IMPACT_KEYS:
            r = ch[key][base]
            cells = [r.median()] + [r[tier_of.reindex(r.index) == t].median() for t in TIER_CODE]
            out.append(key.ljust(20) + "".join(f"{100 * (np.exp(c) - 1):+.0f}%".rjust(18)
                                               for c in cells))
        out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------
# стоимость исполнения по размеру заявки, реальная глубина, вес λ (разделы 6.1, 6.3)
# --------------------------------------------------------------------------
#
# `panel_exec_cost.csv` - те же тикер-дни выборок main и base2020. На каждом
# снимке рыночная заявка заданного размера проходит по видимым уровням
# противоположной стороны; `cost_*` - медиана за день отклонения средней цены
# исполнения от средней котировки, б.п., среднее покупки и продажи; `fill_*` -
# доля снимков, где 50 уровней покрыли заявку. `absvr5_l*` - |VR(5)−1| ряда
# w(λ) = m + λ(s/2)I. `cpi_ratio` - ИПЦ месяца к среднему 2021 года.
# Определение - data/efficiency_exec_cost.yaml. Разведочный расчёт.

EC_SIZES = ("0p01", "0p1", "0p5", "1p0", "5p0")
EC_SIZE_CODE = {"0p01": "s001", "0p1": "s01", "0p5": "s05", "1p0": "s1", "5p0": "s5"}
EC_DEPTH = {"depth_best_rub": "dbest", "depth_top5_rub": "dtop5",
            "depth_top10_rub": "dtop10", "depth_10bps_rub": "d10bps"}
EC_LAMBDAS = {"0p0": "l0", "0p25": "l025", "0p5": "l05", "1p0": "l1", "1p5": "l15", "2p0": "l2"}
EC_PERIODS = ["2020-H2", "2021", "2022-H2", "2023", "2024", "2025"]
EC_BASES = ("2021", "2020-H2")


def exec_cost_panel(rv: pd.DataFrame | None) -> pd.DataFrame | None:
    """Панель стоимости исполнения с глубиной, оборотом и волатильностью из panel_revision."""
    if rv is None or not (DATA / "panel_exec_cost.csv").exists():
        return None
    ec = load("panel_exec_cost")
    keys = ["sample", "period", "ticker", "date"]
    cols = keys + list(EC_DEPTH) + ["turnover_rub", "realized_vol_bps", "tier"]
    df = ec.merge(rv[rv["sample"].isin(["main", "base2020"])][cols], on=keys, how="inner")
    turn = pd.to_numeric(df["turnover_rub"], errors="coerce").where(lambda s: s > 0)
    for k in EC_DEPTH:
        df[k + "_real"] = df[k] / df["cpi_ratio"]
        df[k + "_turn"] = df[k] / turn
    return df


def _ec_measures() -> dict[str, str]:
    """Ключ панели -> короткое имя в опубликованных значениях."""
    m = {f"cost_{r}_{s}": f"c{r}_{EC_SIZE_CODE[s]}" for r in ("nom", "real") for s in EC_SIZES}
    for k, s in EC_DEPTH.items():
        m.update({k: s, k + "_real": s + "_real", k + "_turn": s + "_turn"})
    return m


def _ec_boot_keys() -> list[str]:
    return ([f"cost_{r}_{s}" for r in ("nom", "real") for s in EC_SIZES]
            + [f"depth_{d}_rub_{v}" for v in ("real", "turn") for d in ("best", "top5", "top10")])


def _ticker_period_medians(df: pd.DataFrame, key: str) -> pd.DataFrame:
    v = pd.to_numeric(df[key], errors="coerce")
    d = df[np.isfinite(v) & (v > 0)]
    return d.groupby(["ticker", "period"])[key].median().unstack()


def exec_cost_numbers(df: pd.DataFrame):
    """Величины раздела 6.1 (стоимость исполнения, глубина) и 6.3 (вес λ)."""
    exact: dict[str, str] = {}
    tol_p: dict[str, float] = {}
    tier_of = df.groupby("ticker")["tier"].first()
    groups = [(None, "all")] + list(TIER_CODE.items())

    def pct(x: float) -> str:
        return _sgn(100 * (np.exp(x) - 1), 0) + "%"

    def of(s: pd.Series, t):
        return s if t is None else s[tier_of.reindex(s.index) == t]

    for key, short in _ec_measures().items():
        g = _ticker_period_medians(df, key)
        for base in EC_BASES:
            if base not in g or not all(p in g for p in POST):
                continue
            ok = g[POST + [base]].notna().all(axis=1)
            ch = np.log(g.loc[ok, POST].mean(axis=1) / g.loc[ok, base])
            for t, code in groups:
                exact[f"ec_ch_{short}_{base.replace('-', '')}_{code}"] = pct(of(ch, t).median())
        if key.startswith("cost_"):
            for p in EC_PERIODS:
                col = g[p] if p in g else pd.Series(dtype=float)
                for t, code in groups:
                    v = of(col.dropna(), t)
                    exact[f"ec_lv_{short}_{p.replace('-', '')}_{code}"] = (
                        _ru(float(v.median()), 2) if v.size else "н/д")

    for key in _ec_boot_keys():
        short = _ec_measures()[key]
        v = pd.to_numeric(df[key], errors="coerce")
        pos = df[np.isfinite(v) & (v > 0)]
        for base in EC_BASES:
            b = base.replace("-", "")
            for t, code in groups:
                d = pos if t is None else pos[pos["tier"] == t]
                name = f"ec_c_{short}_{b}_{code}"
                a, p = _base_post(d, (base,))
                est, draws, _ = diff_draws(a, p, key, np.log)
                exact[name + "_raw"] = pct(est)
                tol_p[name + "_raw_p"] = _p_of(draws)
                beta, coefs, _ = fe_draws(d, key, np.log, (base,))
                exact[name + "_fe"] = pct(beta)
                tol_p[name + "_fe_p"] = _p_of(coefs)

    # Доля исполнимых снимков: среднее по тикер-дням периода, худший период.
    for s in EC_SIZES:
        for t, code in groups:
            d = df if t is None else df[df["tier"] == t]
            m = d.groupby("period")[f"fill_nom_{s}"].mean()
            exact[f"ec_fill_cnom_{EC_SIZE_CODE[s]}_min_{code}"] = f"{round(100 * m.min())}%"

    main = df[df["sample"] == "main"]
    for lam, code_l in EC_LAMBDAS.items():
        key = f"absvr5_l{lam}"
        for t, code in groups:
            d = main if t is None else main[main["tier"] == t]
            d = d[np.isfinite(pd.to_numeric(d[key], errors="coerce"))]
            lvl = d.loc[d["period"] == PRE, key].mean()
            exact[f"ec_lam_{code_l}_2021_{code}"] = _ru(lvl, 3)
            exact[f"ec_lam_{code_l}_d_{code}"] = _sgn(d.loc[d["period"].isin(POST), key].mean() - lvl, 3)
    exact["ec_n"] = f"{len(df):,}".replace(",", " ")
    return exact, tol_p


def table_exec_cost(df: pd.DataFrame) -> str:
    """Стоимость исполнения по размеру заявки и вес λ: изменения к 2021 году."""
    exact, _ = exec_cost_numbers(df)
    out = ["", "Стоимость исполнения: медиана по бумагам изменения 2023-2025 к 2021 году", "",
           "размер, млн руб.".ljust(20) + "".join(c.rjust(18) for c in ["все"] + list(TIER_CODE))]
    for s in EC_SIZES:
        out.append(s.replace("p", ",").ljust(20) + "".join(
            exact[f"ec_ch_cnom_{EC_SIZE_CODE[s]}_2021_{c}"].rjust(18)
            for c in ["all"] + list(TIER_CODE.values())))
    out += ["", "|VR(5)−1| ряда w(λ): уровень 2021 года и изменение к 2023-2025", ""]
    for lam, c in EC_LAMBDAS.items():
        out.append(f"λ = {lam.replace('p', ','):<6}{exact[f'ec_lam_{c}_2021_all']:>10}"
                   f"{exact[f'ec_lam_{c}_d_all']:>10}")
    return "\n".join(out)


# --------------------------------------------------------------------------
# сверка с опубликованными значениями
# --------------------------------------------------------------------------

def _ru(x: float, nd: int) -> str:
    """Формат чисел статьи: десятичная запятая и типографский минус."""
    return "н/д" if not np.isfinite(x) else f"{x:.{nd}f}".replace("-", "−").replace(".", ",")


def check(df: pd.DataFrame) -> int:
    """Сверить пересчитанные величины с опубликованными. Возвращает число расхождений.

    Точечные оценки и границы интервалов с фиксированным начальным значением
    генератора сверяются после округления. Для p и δ_min используется допуск.
    """
    ref_path = DATA / "reference_numbers.json"
    required = ("reference_numbers.json", "panel_revision.csv", "panel_1s.csv",
                "linked_tiers.csv", "panel_impact.csv", "panel_exec_cost.csv")
    missing = [name for name in required if not (DATA / name).is_file()]
    if missing:
        print("Неполный пакет 2.0.0, отсутствуют файлы:", ", ".join(missing))
        return 1
    ref = json.loads(ref_path.read_text(encoding="utf-8"))

    exact: dict[str, str] = {}
    tol: dict[str, tuple[float, float]] = {}

    periods = [p for p in ORDER if (df["period"] == p).any()]
    keymap = {"2022-H2": "2022H2"}
    for key, _label, nd, tr in [
            ("vr5_mid", "", 3, ABS1), ("vr30_mid", "", 3, ABS1),
            ("vr5", "", 3, ABS1), ("vr30", "", 3, ABS1)]:
        for p in periods:
            m, _, _ = boot_mean_ci(df[df["period"] == p], key, tr)
            name = "abs_" + key
            exact[f"{name}_{keymap.get(p, p)}"] = _ru(m, nd)
    for key, nd in [("vr5", 3), ("vr30", 3), ("ac1_micro", 3), ("ac1_mid", 3),
                    ("ac1_trade", 3), ("roll_spread_bps", 2), ("quoted_spread_bps", 2),
                    ("ofi_r2_60s", 4), ("ofi_r2_300s", 4), ("realized_vol_bps", 0)]:
        for p in periods:
            m, _, _ = boot_mean_ci(df[df["period"] == p], key)
            exact[f"{key}_{keymap.get(p, p)}"] = _ru(m, nd)

    pre, post = df[df["period"] == PRE], df[df["period"].isin(POST)]
    diffs = [("d_absvr5mid", "vr5_mid", ABS1, 3), ("d_absvr30mid", "vr30_mid", ABS1, 3),
             ("d_absvr5", "vr5", ABS1, 3), ("d_absvr30", "vr30", ABS1, 3),
             ("d_qspread", "quoted_spread_bps", None, 2),
             ("d_roll", "roll_spread_bps", None, 2),
             ("d_ofi60", "ofi_r2_60s", None, 4), ("d_ofi300", "ofi_r2_300s", None, 4),
             ("d_ac1mid", "ac1_mid", None, 3), ("d_ac1micro", "ac1_micro", None, 3),
             ("d_ac1trade", "ac1_trade", None, 3), ("d_vol", "realized_vol_bps", None, 0)]
    for name, key, tr, nd in diffs:
        est, ci, p = boot_diff(pre, post, key, tr)
        exact[name] = ("+" if est >= 0 else "−") + _ru(abs(est), nd)
        exact[name + "_ci"] = _interval(ci, 4 if name == "d_absvr5mid" else nd)
        tol[name + "_p"] = (p, 0.02)

    for name, key, tr in [("fe_absvr5mid", "vr5_mid", ABS1),
                          ("fe_absvr30mid", "vr30_mid", ABS1),
                          ("fe_absvr5", "vr5", ABS1), ("fe_absvr30", "vr30", ABS1),
                          ("fe_ofi60", "ofi_r2_60s", None)]:
        nd = 4 if key.startswith("ofi") else 3
        for with_vol, suffix in ((False, ""), (True, "_vol")):
            beta, ci, p = fe_post(df, key, tr, with_vol=with_vol)
            exact[name + suffix] = _sgn(beta, nd)
            exact[name + suffix + "_ci"] = _interval(ci, nd)
            tol[name + suffix + "_p"] = (p, 0.02)

    for block, tag, lo, hi, p in block_results(df):
        exact[f"bb{block}_{tag}_ci"] = _interval((lo, hi), 3)
        tol[f"bb{block}_{tag}_p"] = (p, 0.02)

    tol_pct: dict[str, float] = {}
    rv = revision_panel()
    if rv is not None:
        p1 = load("panel_1s") if (DATA / "panel_1s.csv").exists() else None
        rv_exact, rv_p, tol_pct = revision_numbers(rv, p1)
        exact.update(rv_exact)
        tol.update({k: (v, 0.02) for k, v in rv_p.items()})
        im = impact_panel(rv)
        if im is not None:
            im_exact, im_p = impact_numbers(im)
            exact.update(im_exact)
            tol.update({k: (v, 0.02) for k, v in im_p.items()})
        ec = exec_cost_panel(rv)
        if ec is not None:
            ec_exact, ec_p = exec_cost_numbers(ec)
            exact.update(ec_exact)
            tol.update({k: (v, 0.02) for k, v in ec_p.items()})

    n_exact = n_bad = n_ci = n_ci_bad = 0
    bad: list[str] = []
    missing_keys = (set(exact) | set(tol) | set(tol_pct)) - ref.keys()
    if missing_keys:
        print("В файле для сверки нет значений:", ", ".join(sorted(missing_keys)))
        return 1
    for name, got in exact.items():
        is_ci = name.endswith(("_ci", "_ci90", "_lo90_pct", "_hi90_pct"))
        n_ci += int(is_ci)
        n_exact += int(not is_ci)
        if str(ref[name]).strip() != got:
            n_ci_bad += int(is_ci)
            n_bad += int(not is_ci)
            bad.append(f"  {name}: опубликовано {ref[name]}, пересчитано {got}")
    n_tol = n_tol_bad = 0
    for name, (got, _eps) in tol.items():
        n_tol += 1
        txt = str(ref[name]).replace("<", "").replace("=", "").replace(",", ".").strip()
        try:
            want = float(txt)
        except ValueError:
            n_tol_bad += 1
            bad.append(f"  {name}: некорректное p-значение {ref[name]}")
            continue
        if not (0 <= want <= 1 and 0 <= got <= 1):
            n_tol_bad += 1
            bad.append(f"  {name}: p вне интервала [0, 1], {want} и {got}")
            continue
        # p = 2·min(доля), доля ~ Bin(B, ·): стандартная ошибка одной оценки
        # равна 2·√(f(1−f)/B). Допуск в четыре такие ошибки, а не круглая
        # константа: при p около 0,7 бутстрап-шум втрое больше, чем при p = 0,05.
        f = min(max(want / 2, 1e-4), 0.5)
        eps = max(0.01, 4 * 2 * np.sqrt(f * (1 - f) / BOOT))
        if abs(want - got) > eps and not (want < 0.001 and got < 0.01):
            n_tol_bad += 1
            bad.append(f"  {name}: опубликовано {ref[name]}, пересчитано {got:.4f} "
                       f"(допуск {eps:.3f})")

    # δ_min - граница 90%-интервала, делённая на уровень базы: квантиль бутстрапа,
    # а не доля реплик. При B = 4000 его шум - десятые доли процентного пункта;
    # допуск 0,5 п.п. ловит ошибку в расчёте, но не разницу розыгрышей.
    n_pct = n_pct_bad = 0
    for name, got in tol_pct.items():
        n_pct += 1
        want = float(str(ref[name]).replace("%", "").replace(",", ".").strip())
        if not np.isfinite(want - got) or abs(want - got) > 0.5:
            n_pct_bad += 1
            bad.append(f"  {name}: опубликовано {ref[name]}, пересчитано {got:.1f}% (допуск 0,5 п.п.)")

    print("\nСверка с опубликованными значениями")
    print(f"  точечные оценки: {n_exact} сверено, расхождений {n_bad}")
    print(f"  доверительные интервалы и относительные границы: {n_ci} сверено, "
          f"расхождений {n_ci_bad}")
    print(f"  p-значения (допуск 4 бутстрап-ошибки): {n_tol} сверено, "
          f"расхождений {n_tol_bad}")
    print(f"  пороги эквивалентности δ_min (допуск 0,5 п.п.): {n_pct} сверено, "
          f"расхождений {n_pct_bad}")
    if bad:
        print("\n".join(bad))
    else:
        print("  все сверенные величины совпали")
    return n_bad + n_ci_bad + n_tol_bad + n_pct_bad


# --------------------------------------------------------------------------
# показатели из снимков книги (пример формата)
# --------------------------------------------------------------------------

def variance_ratio(r: np.ndarray, q: int) -> tuple[float, float]:
    """VR(q) и робастный к гетероскедастичности z (Lo, MacKinlay, 1988, версия M2).

    VR = Var(q-шаговой доходности) / (q · Var(1-шаговой)); VR = 1 - случайное
    блуждание. Обычный статистик на финансовых рядах даёт ложную значимость,
    поэтому используется робастная версия.
    """
    r = r[np.isfinite(r)]
    n = r.size
    if n < q * 3 or q < 2:
        return float("nan"), float("nan")
    mu = r.mean()
    dev = r - mu
    var1 = (dev @ dev) / (n - 1)
    if var1 <= 0:
        return float("nan"), float("nan")
    csum = np.concatenate([[0.0], np.cumsum(r)])
    qsum = csum[q:] - csum[:-q]
    var_q = ((qsum - q * mu) ** 2).sum() / (q * (n - q + 1) * (1.0 - q / n))
    vr = var_q / var1
    dev2 = dev ** 2
    denom = dev2.sum() ** 2
    theta = sum((2.0 * (q - j) / q) ** 2 * (dev2[j:] @ dev2[:-j]) / denom
                for j in range(1, q))
    z = (vr - 1.0) / np.sqrt(theta) if theta > 0 else float("nan")
    return float(vr), float(z)


def autocorr(r: np.ndarray, lag: int = 1) -> float:
    r = r[np.isfinite(r)]
    if r.size <= lag + 2 or r[:-lag].std() == 0 or r[lag:].std() == 0:
        return float("nan")
    return float(np.corrcoef(r[:-lag], r[lag:])[0, 1])


def roll_spread_bps(price: np.ndarray) -> float:
    """Эффективный спред по Roll (1984): s = 2·√(−Cov(Δp_t, Δp_{t−1})), б.п.

    При неотрицательной ковариации модель неприменима и оценка не определена:
    возвращается NaN, а не ноль. Ноль занижал бы средний спред тем сильнее,
    чем чаще встречаются такие дни.
    """
    p = price[np.isfinite(price)]
    if p.size < 100:
        return float("nan")
    dp = np.diff(p)
    if dp.size < 50 or dp.std() == 0:
        return float("nan")
    cov = np.cov(dp[1:], dp[:-1])[0, 1]
    if cov >= 0:
        return float("nan")
    return float(2.0 * np.sqrt(-cov) / p.mean() * 1e4)


def metrics_from_snapshots(s: pd.DataFrame, grid_ms: int = 5000) -> dict:
    """Показатели тикер-дня из снимков книги - тот шаг, которого нет в панели.

    Вход - ровно то, что видно в потоковом режиме: лучшие котировки с объёмами
    и цена последней сделки в интервале. Ничего из полного журнала заявок здесь
    не используется.
    """
    pb = s["bid_px_e6"].to_numpy(float)
    pa = s["ask_px_e6"].to_numpy(float)
    qb = s["bid_qty"].to_numpy(float)
    qa = s["ask_qty"].to_numpy(float)
    two_sided = (pb > 0) & (pa > 0)

    total = qb + qa
    micro = np.where(two_sided & (total > 0), (pb * qa + pa * qb) / total, np.nan)
    mid = np.where(two_sided, (pb + pa) / 2, np.nan)
    spread = np.where(two_sided, (pa - pb) / mid * 1e4, np.nan)

    def ret(p, lag=1):
        out = np.full(p.shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lag:] = np.log(p[lag:] / p[:-lag]) * 1e4
        return out

    def fwd(p, h):
        out = np.full(p.shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:-h] = np.log(p[h:] / p[:-h]) * 1e4
        return out

    # OFI на лучшем уровне (Cont, Kukanov, Stoikov, 2014), накопленный за 60 с
    e_b = np.where(pb[1:] >= pb[:-1], qb[1:], 0) - np.where(pb[1:] <= pb[:-1], qb[:-1], 0)
    e_a = np.where(pa[1:] <= pa[:-1], qa[1:], 0) - np.where(pa[1:] >= pa[:-1], qa[:-1], 0)
    ofi = np.concatenate([[0.0], (e_b - e_a).astype(float)])
    step_s = grid_ms / 1000.0
    win = max(1, round(60 / step_s))
    if win > 1:
        cs = np.cumsum(ofi)
        roll = np.full(ofi.shape, np.nan)
        roll[win - 1:] = cs[win - 1:] - np.concatenate([[0.0], cs[:-win]])
        ofi = roll

    last = s["last_px_e6"].to_numpy(float)
    trade_px = np.where(last > 0, last, np.nan)
    trade_px = trade_px[np.isfinite(trade_px)]

    r_micro = ret(micro)
    r_mid = ret(mid)
    fr = fwd(micro, max(1, round(60 / step_s)))
    ok = np.isfinite(ofi) & np.isfinite(fr)
    r2 = (float(np.corrcoef(ofi[ok], fr[ok])[0, 1] ** 2)
          if ok.sum() >= 100 and ofi[ok].std() > 0 and fr[ok].std() > 0 else np.nan)

    vr5_mid, _ = variance_ratio(r_mid[np.isfinite(r_mid)], 5)
    vr5, z5 = variance_ratio(r_micro[np.isfinite(r_micro)], 5)
    return {
        "n_obs": int(np.isfinite(micro).sum()),
        "vr5_mid": vr5_mid, "vr5": vr5, "vr5_z": z5,
        "ac1_mid": autocorr(r_mid), "ac1_micro": autocorr(r_micro),
        "ac1_trade": autocorr(ret(trade_px)),
        "roll_spread_bps": roll_spread_bps(trade_px),
        "quoted_spread_bps": float(np.nanmedian(spread)),
        "ofi_r2_60s": r2,
        "realized_vol_bps": float(np.sqrt(np.nansum(r_micro ** 2))),
    }


def example() -> str:
    """Показать, как показатели получаются из снимков книги.

    `data/example_snapshots.csv` - синтетический тикер-день с ЗАДАННЫМИ
    свойствами: середина котировки идёт случайным блужданием, спред постоянен,
    сделки чередуются между лучшим спросом и предложением. Реальные котировки
    Московской биржи распространять нельзя, поэтому пример смоделирован; формат
    полей и способ расчёта - те же, что в основном прогоне.

    Проверяется не совпадение с панелью, а поведение оценок: на средней
    котировке VR(5) должен быть около единицы, автокорреляция цен сделок -
    заметно отрицательной (бид-аск отскок), оценка Ролла - близкой к заданному
    спреду, а микроцена - показывать возвратность, которой в средней нет.
    """
    p = DATA / "example_snapshots.csv"
    if not p.exists():
        return "\nнет data/example_snapshots.csv"
    s = pd.read_csv(p)
    meta_path = DATA / "example_snapshots.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    m = metrics_from_snapshots(s)

    out = ["", "Пример: показатели из снимков книги (синтетический день)", "",
           f"снимков: {len(s)}, шаг сетки: {meta.get('grid_ms', 5000)} мс"]
    if meta:
        out.append(f"заданный спред: {meta['spread_bps']:.2f} б.п.; "
                   f"волатильность шага: {meta['sigma_bps']:.1f} б.п.")
    out += ["",
            "показатель".ljust(30) + "получено".rjust(12) + "   ожидание",
            "VR(5) средней котировки".ljust(30) + _f(m["vr5_mid"], 3).rjust(12)
            + "   около 1 (случайное блуждание)",
            "VR(5) микроцены".ljust(30) + _f(m["vr5"], 3).rjust(12)
            + "   ниже 1 (возвратность от очереди)",
            "автокорр r(цена сделки)".ljust(30) + _f(m["ac1_trade"], 3).rjust(12)
            + "   отрицательна (бид-аск отскок)",
            "Roll-спред, б.п.".ljust(30) + _f(m["roll_spread_bps"], 2).rjust(12)
            + (f"   около {meta['spread_bps']:.2f} (заданный спред)" if meta else ""),
            "котируемый спред, б.п.".ljust(30) + _f(m["quoted_spread_bps"], 2).rjust(12)
            + (f"   {meta['spread_bps']:.2f} по построению" if meta else "")]
    return "\n".join(out)


# --------------------------------------------------------------------------
# рисунки
# --------------------------------------------------------------------------

def figures(df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    periods = [p for p in ORDER if (df["period"] == p).any()]
    x = np.arange(len(periods))

    def series(key, tr):
        m, lo, hi = [], [], []
        for p in periods:
            a, b_, c = boot_mean_ci(df[df["period"] == p], key, tr)
            m.append(a); lo.append(a - b_); hi.append(c - a)
        return np.array(m), np.array([lo, hi])

    for fname, ylabel, specs, hline in [
            ("spread.png", "спред, б.п.",
             [("quoted_spread_bps", "котируемый", None),
              ("roll_spread_bps", "по Роллу", None)], None),
            ("price_variable.png", "|VR(5)−1|",
             [("vr5_mid", "средняя котировка", ABS1),
              ("vr5", "микроцена", ABS1)], 0.0)]:
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        for key, lbl, tr in specs:
            m, err = series(key, tr)
            ax.errorbar(x, m, yerr=err, marker="o", capsize=3, label=lbl)
        if hline is not None:
            ax.axhline(hline, color="0.3", lw=0.8, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(periods)
        ax.set_ylabel(ylabel); ax.legend()
        fig.tight_layout(); fig.savefig(out_dir / fname, dpi=300)
        plt.close(fig)

    tiers = [t for t in df["tier"].dropna().unique()]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for t in tiers:
        ys = [ABS1(pd.to_numeric(
            df[(df["period"] == p) & (df["tier"] == t)]["vr5_mid"],
            errors="coerce").dropna().to_numpy()).mean() for p in periods]
        ax.plot(x, ys, marker="o", label=t)
    ax.axhline(0, color="0.3", lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(periods)
    ax.set_ylabel("|VR(5)−1| средней котировки"); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "tiers.png", dpi=300)
    plt.close(fig)
    print(f"рисунки -> {out_dir}")


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="сверить с опубликованными числами")
    ap.add_argument("--example", action="store_true",
                    help="показать расчёт показателей из снимков книги")
    ap.add_argument("--figures", action="store_true", help="построить рисунки (matplotlib)")
    ap.add_argument("--data", type=Path, default=None, help="каталог с данными")
    args = ap.parse_args()

    global DATA
    if args.data:
        DATA = args.data

    uni = universe()
    df = attach(load("panel_5s"), uni)
    print(f"панель: {len(df)} тикер-дней, {df['ticker'].nunique()} бумаг, "
          f"{df['date'].nunique()} дат, периоды {sorted(df['period'].unique())}")

    print(table_periods(df))
    print(table_prepost(df))
    print(table_fe(df))
    print(table_blocks(df))
    print(table_tiers(df))
    print(table_decomposition())
    print(table_net_edge())
    print(table_ofi_horizon())
    print(section_breaks(df))
    rv = revision_panel()
    if rv is not None:
        print(table_revision(rv))
        im = impact_panel(rv)
        if im is not None:
            print(table_impact(im))
        ec = exec_cost_panel(rv)
        if ec is not None:
            print(table_exec_cost(ec))

    if args.example:
        print(example())

    if args.figures:
        figures(df, HERE / "figures")

    if args.check:
        raise SystemExit(1 if check(df) else 0)


if __name__ == "__main__":
    main()

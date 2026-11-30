"""Inferência: previsão das próximas semanas para um município."""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .features import (ALERT_LABELS, alert_level, clean_city, make_horizon_rows,
                       prepare_city)


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODELS_DIR / "dengue_model.joblib")


def _future_channel(clean: pd.DataFrame, year: int, week: int, n_years: int = 5):
    """Mediana e Q3 históricos (anos anteriores) para uma semana futura."""
    hist = clean[(clean["week"] == week) & (clean["year"] < year) &
                 (clean["year"] >= year - n_years)]
    if len(hist) < 3:
        return np.nan, np.nan
    by_year = hist.groupby("year")["incid"].mean()
    return float(by_year.median()), float(by_year.quantile(0.75))


def forecast(raw_city: pd.DataFrame, drop_last: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retorna (histórico preparado, previsão para os horizontes do modelo).

    drop_last: semanas mais recentes descartadas por atraso de notificação.
    """
    bundle = load_model()
    raw_city = raw_city.sort_values("se")
    if drop_last > 0:
        raw_city = raw_city.iloc[:-drop_last]
    base = prepare_city(raw_city)
    clean = clean_city(raw_city)
    last = base.iloc[-1]
    pop = float(last["pop"])

    rows = []
    for h in bundle["horizons"]:
        x = make_horizon_rows(base, h, with_target=False).iloc[[-1]][bundle["features"]]
        m = bundle["models"][h]
        p, lo, hi = (float(m[k].predict(x)[0]) for k in ("point", "lo", "hi"))
        lo, hi = min(lo, p), max(hi, p)
        target_date = last["date"] + pd.Timedelta(weeks=h)
        target_week = int(((last["week"] - 1 + h) % 52) + 1)
        med, q3 = _future_channel(clean, target_date.year, target_week)
        incid = float(np.expm1(max(p, 0)))
        rows.append({
            "h": h, "date": target_date, "week": target_week,
            "incid": incid,
            "cases": incid * pop / 1e5,
            "cases_lo": float(np.expm1(max(lo, 0))) * pop / 1e5,
            "cases_hi": float(np.expm1(max(hi, 0))) * pop / 1e5,
            "chan_med": med, "chan_q3": q3,
            "level": int(alert_level([incid], [med], [q3])[0]) if not np.isnan(q3) else None,
        })
    fc = pd.DataFrame(rows)
    fc["level_label"] = fc["level"].map(lambda v: ALERT_LABELS[v] if v is not None else "—")
    return base, fc

"""Engenharia de features e definição do alerta (canal endêmico).

Para cada município e semana de referência t, as features usam APENAS informação
disponível até t. O alvo é a incidência (log) na semana t+h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONS

CLIMATE_COLS = ["temp_min", "temp_med", "temp_max", "umid_min", "umid_med", "umid_max"]
CLIP = {"temp_min": (-5, 40), "temp_med": (0, 42), "temp_max": (0, 45),
        "umid_min": (0, 100), "umid_med": (0, 100), "umid_max": (0, 100)}

ALERT_LABELS = ["Baixo", "Alerta", "Epidemia"]


def clean_city(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena, garante série semanal contínua e trata clima (outliers + faltantes)."""
    df = df.sort_values("date").copy()
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="7D")
    df = df.set_index("date").reindex(full).rename_axis("date").reset_index()
    df["geocode"] = df["geocode"].ffill().bfill()
    df["city"] = df["city"].ffill().bfill()
    df["pop"] = df["pop"].ffill().bfill()
    df["cases"] = df["cases"].fillna(0)
    # recompõe SE a partir da data, caso alguma semana tenha sido inserida
    df["se"] = df["se"].ffill().astype(int)
    for c in CLIMATE_COLS:
        lo, hi = CLIP[c]
        df[c] = df[c].where(df[c].between(lo, hi))
        df[c] = df[c].interpolate(limit=4).ffill().bfill()
    df["year"] = df["se"] // 100
    df["week"] = (df["se"] % 100).clip(upper=52)
    df["incid"] = df["cases"] / df["pop"] * 1e5          # casos por 100 mil hab.
    df["y"] = np.log1p(df["incid"])                         # escala do modelo
    return df


def add_endemic_channel(df: pd.DataFrame, n_years: int = 5) -> pd.DataFrame:
    """Canal endêmico: mediana e Q3 da incidência na mesma semana nos n anos anteriores.

    Método clássico de vigilância epidemiológica (Ministério da Saúde).
    Usa apenas anos passados -> sem vazamento.
    """
    piv = df.pivot_table(index="year", columns="week", values="incid", aggfunc="mean")
    med, q3 = {}, {}
    for year in piv.index:
        past = piv.loc[(piv.index < year) & (piv.index >= year - n_years)]
        if len(past) >= 3:
            med[year] = past.median()
            q3[year] = past.quantile(0.75)
    med_df = pd.DataFrame(med).T.stack().rename("chan_med")
    q3_df = pd.DataFrame(q3).T.stack().rename("chan_q3")
    chan = pd.concat([med_df, q3_df], axis=1)
    chan.index.names = ["year", "week"]
    return df.merge(chan.reset_index(), on=["year", "week"], how="left")


def alert_level(incid, med, q3) -> np.ndarray:
    """0 = Baixo (abaixo da mediana histórica), 1 = Alerta (entre mediana e Q3),
    2 = Epidemia (acima do Q3). Um piso de 1 caso/100 mil evita alarmes em
    cidades com canal endêmico próximo de zero."""
    incid, med, q3 = (np.asarray(a, dtype=float) for a in (incid, med, q3))
    med = np.maximum(med, 0.5)
    q3 = np.maximum(q3, 1.0)
    lvl = np.where(incid > q3, 2, np.where(incid > med, 1, 0))
    return lvl


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features na semana de referência t (comuns a todos os horizontes)."""
    df = df.copy()
    g = df["y"]
    for lag in range(8):
        df[f"y_lag{lag}"] = g.shift(lag)
    df["y_ma4"] = g.rolling(4).mean()
    df["y_ma8"] = g.rolling(8).mean()
    df["y_std8"] = g.rolling(8).std()
    df["y_diff1"] = g - g.shift(1)
    df["y_diff4"] = g - g.shift(4)
    df["y_max52"] = g.rolling(52).max()
    df["y_mean52"] = g.rolling(52).mean()
    # carga acumulada da temporada (últimas 26 semanas) — imunidade de rebanho parcial
    df["y_sum26"] = np.log1p(df["incid"].rolling(26).sum())
    df["y_sum52"] = np.log1p(df["incid"].rolling(52).sum())
    # clima: médias móveis (o mosquito responde ao clima com defasagem de semanas)
    for c in ["temp_min", "temp_med", "temp_max", "umid_med", "umid_min"]:
        df[f"{c}_ma4"] = df[c].rolling(4).mean()
        df[f"{c}_ma8"] = df[c].rolling(8).mean()
        df[f"{c}_ma4_lag4"] = df[c].rolling(4).mean().shift(4)
    df["log_pop"] = np.log(df["pop"])
    return df


def make_horizon_rows(df: pd.DataFrame, h: int, with_target: bool = True) -> pd.DataFrame:
    """Adiciona features dependentes do horizonte h e (opcionalmente) o alvo y(t+h)."""
    out = df.copy()
    g = out["y"]
    # mesmo período no ano anterior / há dois anos, alinhado à semana-alvo
    out["y_target_lastyear"] = g.shift(52 - h)
    out["y_target_2years"] = g.shift(104 - h)
    target_week = ((out["week"] - 1 + h) % 52) + 1
    out["target_week_sin"] = np.sin(2 * np.pi * target_week / 52)
    out["target_week_cos"] = np.cos(2 * np.pi * target_week / 52)
    out["target_week"] = target_week
    out["h"] = h
    if with_target:
        out["target"] = g.shift(-h)
        out["target_incid"] = out["incid"].shift(-h)
        out["target_cases"] = out["cases"].shift(-h)
        out["target_chan_med"] = out["chan_med"].shift(-h)
        out["target_chan_q3"] = out["chan_q3"].shift(-h)
        out["target_se"] = out["se"].shift(-h)
    return out


FEATURES = (
    [f"y_lag{i}" for i in range(8)]
    + ["y_ma4", "y_ma8", "y_std8", "y_diff1", "y_diff4", "y_max52", "y_mean52",
       "y_sum26", "y_sum52"]
    + [f"{c}_{s}" for c in ["temp_min", "temp_med", "temp_max", "umid_med", "umid_min"]
       for s in ["ma4", "ma8", "ma4_lag4"]]
    + ["log_pop", "y_target_lastyear", "y_target_2years",
       "target_week_sin", "target_week_cos"]
)


def prepare_city(raw_city: pd.DataFrame) -> pd.DataFrame:
    """Pipeline completo para um município: limpeza + canal endêmico + features."""
    return build_features(add_endemic_channel(clean_city(raw_city)))


def build_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Dataset de treino empilhado (município × semana × horizonte)."""
    parts = []
    for _, city_df in raw.groupby("geocode"):
        base = prepare_city(city_df)
        for h in HORIZONS:
            parts.append(make_horizon_rows(base, h))
    data = pd.concat(parts, ignore_index=True)
    data = data.dropna(subset=FEATURES + ["target"])
    data["target_se"] = data["target_se"].astype(int)
    return data

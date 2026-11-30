"""Coleta de dados do InfoDengue (casos notificados + clima por semana epidemiológica).

Usamos apenas dados brutos: casos notificados, população e clima.
Saídas de modelos do próprio InfoDengue (casos_est, Rt, nivel, p_rt1, receptivo,
transmissao...) são descartadas — o nosso modelo é treinado do zero.
"""
from __future__ import annotations

import io
import time

import pandas as pd
import requests

from .config import API_URL, CITIES, RAW_DIR, YEAR_END, YEAR_START

KEEP_COLS = {
    "data_iniSE": "date",
    "SE": "se",
    "casos": "cases",
    "pop": "pop",
    "tempmin": "temp_min",
    "tempmed": "temp_med",
    "tempmax": "temp_max",
    "umidmin": "umid_min",
    "umidmed": "umid_med",
    "umidmax": "umid_max",
    "municipio_nome": "city",
}


def fetch_city(geocode: int, year_start: int = YEAR_START, year_end: int = YEAR_END,
               disease: str = "dengue", retries: int = 3) -> pd.DataFrame:
    """Baixa a série semanal de um município na API do InfoDengue."""
    params = {
        "geocode": geocode, "disease": disease, "format": "csv",
        "ew_start": 1, "ew_end": 53, "ey_start": year_start, "ey_end": year_end,
    }
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(API_URL, params=params, timeout=60)
            r.raise_for_status()
            r.encoding = "utf-8"
            df = pd.read_csv(io.StringIO(r.text))
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"Falha ao baixar {geocode}: {last_err}")

    if df.empty:
        return df
    df = df[list(KEEP_COLS)].rename(columns=KEEP_COLS)
    df["geocode"] = geocode
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("se").drop_duplicates("se", keep="last").reset_index(drop=True)
    return df


def download_all(force: bool = False) -> pd.DataFrame:
    """Baixa (ou lê do cache) todas as cidades de treino e devolve um único DataFrame."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for geocode, expected in CITIES.items():
        path = RAW_DIR / f"{geocode}.csv"
        if path.exists() and not force:
            df = pd.read_csv(path, parse_dates=["date"])
        else:
            df = fetch_city(geocode)
            if df.empty:
                print(f"[aviso] {geocode} ({expected}) sem dados — ignorado")
                continue
            df.to_csv(path, index=False)
            time.sleep(0.5)  # gentileza com a API
        df["city"] = expected
        print(f"{expected:<25} {len(df):4d} semanas  {df['se'].min()}–{df['se'].max()}")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    data = download_all()
    print(f"\nTotal: {len(data)} linhas, {data['geocode'].nunique()} municípios")

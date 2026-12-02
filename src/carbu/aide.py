"""« Et si on aidait les modèles ? » — deux façons de leur donner plus que l'historique.

1. oracle : on donne au modèle le VRAI cours du Brent sur les 7 jours à venir
   (covariable « connue dans le futur »). Impossible en pratique, mais c'est un
   plafond : si le modèle ne progresse pas même avec la réponse sous les yeux,
   c'est qu'il ne sait pas exploiter le lien pétrole → pompe.
2. hybride : on donne au modèle la trajectoire du prix médian national prévue par
   notre régression sur le Brent (passé réel + 7 jours prévus). C'est réalisable
   en production : la connaissance métier entre dans le modèle comme une variable.
3. moyenne : la moyenne simple de la régression et de Timestral + Brent.

Gazole uniquement, mêmes stations et mêmes dates que forecast.py.
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from carbu.evaluate import HORIZONS, marches_quotidiens, prevision_brent_nationale
from carbu.forecast import CONTEXTE, H, echantillon

DATA = Path("data")


def _modeles():
    from t0 import T0Forecaster
    from timestral import TimestralForecaster

    return {
        "timestral": TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu"),
        "t0": T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma"),
    }


def _predire(nom, m, x, cov):
    """cov : (T + H,) covariable connue sur l'historique et l'horizon."""
    B, T = x.shape
    c = np.broadcast_to(cov, (B, 1, T + H)).astype(np.float32).copy()
    if nom == "timestral":
        return m.forecast(x[:, None, :], H, known_covariates=c).median.reshape(B, H).cpu().numpy()
    return m.predict(x, H, quantile_levels=(0.5,), future_covariates=c).median.reshape(B, H).cpu().numpy()


def run(carburant: str = "Gazole", n_stations: int = 300, debut_test: date = date(2025, 1, 6), pas_jours: int = 14) -> Path:
    out_dir = DATA / "aide" / carburant.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    tout = pl.read_parquet(DATA / f"quotidien_{carburant.lower()}.parquet")
    stations = echantillon(carburant, n_stations)
    df = tout.filter(pl.col("station_id").is_in(stations))
    fin = df["date"].max()
    large = (
        df.pivot(on="station_id", index="date", values="prix").sort("date")
        .fill_null(strategy="forward").fill_null(strategy="backward")
    )
    dates = large["date"].to_list()
    ids = [int(c) for c in large.columns[1:]]
    prix = large.drop("date").to_numpy().T
    nat = (
        tout.group_by("date").agg(pl.col("prix").median().alias("med")).sort("date")
        .join(marches_quotidiens(tout["date"].min(), fin), on="date", how="left")
    )
    brent = nat.filter(pl.col("date").is_in(dates)).sort("date")["brent_l"].to_numpy()
    med = nat.filter(pl.col("date").is_in(dates)).sort("date")["med"].to_numpy()

    modeles = _modeles()
    origines = pl.date_range(debut_test, fin - timedelta(days=H), f"{pas_jours}d", eager=True).to_list()
    for o in origines:
        fichier = out_dir / f"{o}.parquet"
        if fichier.exists():
            continue
        t_ = time.time()
        i = dates.index(o)
        x = prix[:, i - CONTEXTE + 1 : i + 1].astype(np.float32)
        oracle = brent[i - CONTEXTE + 1 : i + H + 1]
        trajectoire = np.concatenate(
            [med[i - CONTEXTE + 1 : i + 1], med[i] + np.array([prevision_brent_nationale(nat, o, h) for h in HORIZONS])]
        )
        cols = {"station_id": np.repeat(ids, H), "h": np.tile(np.arange(1, H + 1), len(ids))}
        for nom, m in modeles.items():
            cols[f"{nom}_oracle"] = _predire(nom, m, x, oracle).reshape(-1)
            cols[f"{nom}_hybride"] = _predire(nom, m, x, trajectoire).reshape(-1)
        pl.DataFrame(cols).with_columns(pl.lit(o).alias("origine")).write_parquet(fichier)
        print(f"{o} : {time.time() - t_:.0f} s", flush=True)
    return out_dir


def charger(carburant: str = "Gazole") -> pl.DataFrame:
    return pl.read_parquet(DATA / "aide" / carburant.lower() / "*.parquet").with_columns(
        pl.col("station_id").cast(pl.UInt32), pl.col("h").cast(pl.Int32)
    )

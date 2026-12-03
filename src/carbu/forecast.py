"""Prévisions zero-shot des foundation models, sur le même protocole que les baselines.

Trois modèles, utilisés tels quels (aucun entraînement sur nos données) :
- Timestral-209M (Mistral AI, oct. 2026) — licence MIT modifiée
- t0-gamma (The Forecasting Company, oct. 2026) — Apache 2.0
- Chronos-2 (Amazon, oct. 2025) — Apache 2.0, référence « génération 2025 »

Deux variantes pour chaque modèle :
- seul : le modèle ne voit que l'historique de prix de la station ;
- brent : il voit aussi l'historique du Brent en €/L (covariable « passée » :
  connue jusqu'à la date de prévision, pas au-delà). t0-gamma n'accepte que des
  covariables connues dans le futur ; on lui donne donc le Brent comme seconde
  variable, prévue conjointement avec le prix (mode multivarié).

Pour tenir sur un portable (CPU), on travaille sur un échantillon aléatoire de
stations et une origine toutes les deux semaines. Les résultats sont écrits au fil
de l'eau, origine par origine : un calcul interrompu reprend là où il s'était arrêté.
"""

from __future__ import annotations

import os
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from carbu.evaluate import HORIZONS, marches_quotidiens

DATA = Path("data")
CONTEXTE = 180  # jours d'historique donnés au modèle
H = max(HORIZONS)
MODELES = ("timestral", "t0", "chronos2")


def echantillon(carburant: str, n: int, graine: int = 42) -> list[int]:
    ids = pl.read_parquet(DATA / f"quotidien_{carburant.lower()}.parquet", columns=["station_id"]).unique().sort("station_id")
    return ids.sample(n, seed=graine)["station_id"].to_list()


def charger_modeles() -> dict:
    import torch

    torch.set_num_threads(os.cpu_count() or 4)
    from chronos import Chronos2Pipeline
    from t0 import T0Forecaster
    from timestral import TimestralForecaster

    return {
        "timestral": TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu"),
        "t0": T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma"),
        "chronos2": Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu"),
    }


def _predire(nom: str, modele, x: np.ndarray, brent: np.ndarray | None) -> np.ndarray:
    """x : (B, T) prix ; brent : (T,) ou None. Renvoie la médiane prévue (B, H)."""
    B, T = x.shape
    if nom == "timestral":
        if brent is None:
            return modele.forecast(x, H).median.reshape(B, H).cpu().numpy()
        cov = np.broadcast_to(brent, (B, 1, T)).copy()
        return modele.forecast(x[:, None, :], H, past_covariates=cov).median.reshape(B, H).cpu().numpy()
    if nom == "t0":
        if brent is None:
            return modele.predict(x, H, quantile_levels=(0.5,)).median.reshape(B, H).cpu().numpy()
        xm = np.stack([x, np.broadcast_to(brent, (B, T))], axis=1).reshape(2 * B, T)
        med = modele.predict(xm, H, quantile_levels=(0.5,), group_ids=np.repeat(np.arange(B), 2)).median
        return med.reshape(B, 2, H)[:, 0, :].cpu().numpy()
    if nom == "chronos2":
        import torch

        if brent is None:
            q, _ = modele.predict_quantiles(torch.tensor(x[:, None, :]), prediction_length=H, quantile_levels=[0.5])
        else:
            inp = [{"target": x[i], "past_covariates": {"brent": brent}} for i in range(B)]
            q, _ = modele.predict_quantiles(inp, prediction_length=H, quantile_levels=[0.5])
        return torch.stack([t.reshape(H) for t in q]).numpy()
    raise ValueError(nom)


def run(
    carburant: str,
    n_stations: int = 300,
    debut_test: date = date(2025, 1, 6),
    pas_jours: int = 14,
    modeles: dict | None = None,
) -> Path:
    out_dir = DATA / "fm" / carburant.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    stations = echantillon(carburant, n_stations)
    df = pl.read_parquet(DATA / f"quotidien_{carburant.lower()}.parquet").filter(pl.col("station_id").is_in(stations))
    fin = df["date"].max()
    large = (
        df.pivot(on="station_id", index="date", values="prix").sort("date")
        .fill_null(strategy="forward").fill_null(strategy="backward")
    )
    dates = large["date"].to_list()
    ids = [int(c) for c in large.columns[1:]]
    prix = large.drop("date").to_numpy().T  # (stations, jours)
    brent_l = marches_quotidiens(dates[0], fin).filter(pl.col("date").is_in(dates)).sort("date")["brent_l"].to_numpy()

    modeles = modeles or charger_modeles()
    origines = pl.date_range(debut_test, fin - timedelta(days=H), f"{pas_jours}d", eager=True).to_list()
    for o in origines:
        fichier = out_dir / f"{o}.parquet"
        if fichier.exists():
            continue
        t0_ = time.time()
        i = dates.index(o)
        x = prix[:, i - CONTEXTE + 1 : i + 1].astype(np.float32)
        b = brent_l[i - CONTEXTE + 1 : i + 1].astype(np.float32)
        cols = {"station_id": np.repeat(ids, H), "h": np.tile(np.arange(1, H + 1), len(ids))}
        for nom, m in modeles.items():
            cols[f"{nom}"] = _predire(nom, m, x, None).reshape(-1)
            cols[f"{nom}_brent"] = _predire(nom, m, x, b).reshape(-1)
        pl.DataFrame(cols).with_columns(pl.lit(o).alias("origine")).write_parquet(fichier)
        print(f"{carburant} {o} : {time.time() - t0_:.0f} s", flush=True)
    return out_dir


def charger(carburant: str) -> pl.DataFrame:
    return pl.read_parquet(DATA / "fm" / carburant.lower() / "*.parquet").with_columns(
        pl.col("station_id").cast(pl.UInt32), pl.col("h").cast(pl.Int32)
    )


METHODES = ("naive", "brent", "timestral", "timestral_brent", "t0", "t0_brent", "chronos2", "chronos2_brent")


def comparer(carburant: str, seuil_agite: float = 0.08) -> dict[str, pl.DataFrame]:
    """Erreur absolue moyenne (centimes/L) de toutes les méthodes, sur l'échantillon commun."""
    bt = pl.read_parquet(DATA / f"backtest_{carburant.lower()}.parquet")
    j = bt.join(charger(carburant), on=["station_id", "origine", "h"]).with_columns(
        pl.when(pl.col("mvt_brent") > seuil_agite).then(pl.lit("agité")).otherwise(pl.lit("calme")).alias("regime")
    )
    mae = [((pl.col(m) - pl.col("y")).abs().mean() * 100).round(2).alias(m) for m in METHODES]
    j7 = j.filter(pl.col("h") == 7)
    err_naive = (pl.col("naive") - pl.col("y")).abs()
    return {
        "par_horizon": j.group_by("h").agg(mae).sort("h"),
        "par_regime": j.filter(pl.col("h").is_in([1, 7])).group_by("regime", "h").agg(mae).sort("regime", "h"),
        "bat_naive_j7": j7.select([((pl.col(m) - pl.col("y")).abs() < err_naive).mean().round(3).alias(m) for m in METHODES[1:]]),
        "perd_naive_j7": j7.select([((pl.col(m) - pl.col("y")).abs() > err_naive).mean().round(3).alias(m) for m in METHODES[1:]]),
    }

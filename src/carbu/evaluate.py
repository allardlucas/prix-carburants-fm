"""Backtest glissant des méthodes de référence (baselines).

Protocole :
- Une « origine » par semaine (le lundi) sur la période de test.
- À chaque origine t, chaque méthode prévoit le prix de chaque station à t+1 … t+7,
  avec uniquement l'information disponible à la date t.
- On compare aux prix réellement affichés.

Méthodes :
- naive : « demain = aujourd'hui ». C'est l'adversaire à battre.
- brent : naïve + variation nationale prévue à partir du Brent. Une régression
  linéaire (une par horizon) relie la variation à venir de la médiane nationale
  aux variations récentes du Brent en €/L et à l'élan récent des prix à la pompe.
  On l'applique ensuite à toutes les stations.

Métriques :
- MAE en centimes d'euro par litre.
- MASE : erreur rapportée à la variation quotidienne typique de la station
  (calculée avant la période de test). < 1 = mieux qu'un naïf à un jour.
- Part des (station, origine) où la méthode bat strictement la naïve à 7 jours.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("data")
HORIZONS = range(1, 8)
LITRES_PAR_BARIL = 158.987


def load(carburant: str) -> pl.DataFrame:
    return pl.read_parquet(DATA / f"quotidien_{carburant.lower()}.parquet")


def marches_quotidiens(debut: date, fin: date) -> pl.DataFrame:
    """Brent en €/L, sur tous les jours calendaires (report le week-end)."""
    jours = pl.date_range(debut, fin, "1d", eager=True).alias("date").to_frame()
    m = pl.read_parquet(DATA / "marches.parquet").select(
        "date", (pl.col("brent_eur") / LITRES_PAR_BARIL).alias("brent_l")
    )
    return jours.join(m, on="date", how="left").sort("date").with_columns(pl.col("brent_l").forward_fill())


def _features(nat: pl.DataFrame) -> pl.DataFrame:
    """Variables connues à la date t (aucune information du futur)."""
    b, m = pl.col("brent_l"), pl.col("med")
    return nat.with_columns(
        (b - b.shift(7)).alias("db_0_7"),
        (b.shift(7) - b.shift(14)).alias("db_7_14"),
        (b.shift(14) - b.shift(21)).alias("db_14_21"),
        (b.shift(21) - b.shift(28)).alias("db_21_28"),
        (m - m.shift(7)).alias("dm_0_7"),
    )


FEATS = ["db_0_7", "db_7_14", "db_14_21", "db_21_28", "dm_0_7"]


def prevision_brent_nationale(nat: pl.DataFrame, origine: date, h: int, histo_jours: int = 730) -> float:
    """Variation prévue de la médiane nationale entre origine et origine+h."""
    f = _features(nat).with_columns((pl.col("med").shift(-h) - pl.col("med")).alias("y"))
    train = f.filter(
        (pl.col("date") + timedelta(days=h) <= origine)  # la cible doit être connue à l'origine
        & (pl.col("date") > origine - timedelta(days=histo_jours))
    ).drop_nulls(FEATS + ["y"])
    X = np.column_stack([np.ones(train.height), train.select(FEATS).to_numpy()])
    coef, *_ = np.linalg.lstsq(X, train["y"].to_numpy(), rcond=None)
    x0 = f.filter(pl.col("date") == origine).select(FEATS).to_numpy()[0]
    return float(coef[0] + x0 @ coef[1:])


def backtest(carburant: str, debut_test: date = date(2025, 1, 6), fin: date | None = None) -> pl.DataFrame:
    df = load(carburant)
    fin = fin or df["date"].max()
    nat = (
        df.group_by("date").agg(pl.col("prix").median().alias("med")).sort("date")
        .join(marches_quotidiens(df["date"].min(), fin), on="date", how="left")
    )

    # échelle MASE : variation quotidienne moyenne de chaque station avant le test
    echelle = (
        df.filter(pl.col("date") < debut_test)
        .with_columns(pl.col("prix").diff().abs().over("station_id").alias("d"))
        .group_by("station_id").agg(pl.col("d").mean().alias("echelle"))
        .filter(pl.col("echelle") > 0)
    )

    origines = pl.date_range(debut_test, fin - timedelta(days=max(HORIZONS)), "7d", eager=True)
    base = df.filter(pl.col("date").is_in(origines)).rename({"date": "origine", "prix": "y0"}).drop_nulls()

    lignes = []
    for h in HORIZONS:
        delta = pl.DataFrame(
            {"origine": origines, "delta_nat": [prevision_brent_nationale(nat, o, h) for o in origines]}
        )
        cible = df.select("station_id", (pl.col("date") - timedelta(days=h)).alias("origine"), pl.col("prix").alias("y"))
        lignes.append(
            base.join(cible, on=["station_id", "origine"])
            .join(delta, on="origine")
            .with_columns(
                pl.lit(h).alias("h"),
                pl.col("y0").alias("naive"),
                (pl.col("y0") + pl.col("delta_nat")).alias("brent"),
            )
        )
    res = pl.concat(lignes).drop_nulls("y").join(echelle, on="station_id")

    # contexte de marché à l'origine : le Brent a-t-il beaucoup bougé sur 14 jours ?
    regime = (
        nat.with_columns(((pl.col("brent_l") / pl.col("brent_l").shift(14) - 1).abs()).alias("mvt_brent"))
        .select(pl.col("date").alias("origine"), "mvt_brent")
    )
    return res.join(regime, on="origine", how="left")


def scores(res: pl.DataFrame, methodes=("naive", "brent"), par: list[str] | None = None) -> pl.DataFrame:
    par = par or []
    aggs = []
    for m in methodes:
        err = (pl.col(m) - pl.col("y")).abs()
        aggs += [
            (err.mean() * 100).round(2).alias(f"mae_cts_{m}"),
            (err / pl.col("echelle")).mean().round(3).alias(f"mase_{m}"),
        ]
        if m != "naive":
            aggs.append(
                (err < (pl.col("naive") - pl.col("y")).abs()).mean().round(3).alias(f"bat_naive_{m}")
            )
    return res.group_by(par + ["h"]).agg(aggs).sort(par + ["h"])

"""Du flux brut de changements de prix à une série quotidienne propre par station.

Le flux publie un prix à chaque modification : une station peut changer trois fois
dans la journée ou rester une semaine au même prix. On construit une grille
(station × jour) où le prix du jour est le dernier prix affiché ce jour-là, reporté
tant qu'il ne change pas.

Règles de nettoyage, volontairement simples et explicites :
1. Prix hors de [0,80 € ; 3,50 €] : erreur de saisie (virgule déplacée, 0, 9,999…).
2. Prix à plus de 25 % de la médiane nationale du jour : aberrant.
3. Un prix n'est reporté que 10 jours au plus. Au-delà, on considère que la
   station ne publie plus (fermeture, rupture, travaux).
4. On ne garde que les stations présentes au moins 90 % des jours de la période.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

DATA = Path("data")
CARBURANTS = ("Gazole", "E10")
REPORT_MAX_JOURS = 10
COUVERTURE_MIN = 0.90


def daily_series(carburant: str, debut: date, fin: date) -> pl.DataFrame:
    brut = (
        pl.scan_parquet(DATA / "prix" / "2*.parquet")
        .filter(pl.col("carburant") == carburant)
        .filter(pl.col("prix").is_between(0.80, 3.50))
        .with_columns(pl.col("maj").dt.date().alias("date"))
        .filter(pl.col("date").is_between(debut, fin))
        .unique(["station_id", "maj"], keep="last")
        .sort("station_id", "maj")
        # dernier prix affiché dans la journée
        .group_by("station_id", "date")
        .agg(pl.col("prix").last())
    )
    mediane = brut.group_by("date").agg(pl.col("prix").median().alias("med"))
    brut = (
        brut.join(mediane, on="date")
        .filter((pl.col("prix") / pl.col("med") - 1).abs() <= 0.25)
        .drop("med")
        .collect()
    )

    # grille complète station × jour, puis report du dernier prix connu
    jours = pl.date_range(debut, fin, "1d", eager=True).alias("date")
    grille = brut.select("station_id").unique().join(jours.to_frame(), how="cross")
    serie = (
        grille.join(brut, on=["station_id", "date"], how="left")
        .sort("station_id", "date")
        .with_columns(
            pl.col("prix").forward_fill(limit=REPORT_MAX_JOURS).over("station_id")
        )
    )

    couverture = serie.group_by("station_id").agg(pl.col("prix").is_not_null().mean().alias("couv"))
    garder = couverture.filter(pl.col("couv") >= COUVERTURE_MIN).select("station_id")
    return serie.join(garder, on="station_id").sort("station_id", "date")


def build(debut: date = date(2022, 1, 1), fin: date | None = None) -> list[Path]:
    fin = fin or pl.scan_parquet(DATA / "prix" / "2*.parquet").select(pl.col("maj").max()).collect().item().date()
    sorties = []
    for c in CARBURANTS:
        out = DATA / f"quotidien_{c.lower()}.parquet"
        df = daily_series(c, debut, fin)
        df.write_parquet(out)
        print(f"{c}: {df['station_id'].n_unique()} stations, {df.height:,} lignes -> {out}")
        sorties.append(out)
    return sorties

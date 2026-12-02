"""Que vaut une prévision en euros ? Le cas d'un transporteur.

Hypothèse simplifiée : à chaque date de test, un camion doit faire le plein dans les
7 jours, à sa station habituelle. Il choisit le jour (aujourd'hui ou J+1 … J+7) où
la méthode prévoit le prix le plus bas ; « aujourd'hui » est connu sans erreur. On
mesure le prix réellement payé.

Repères :
- toujours aujourd'hui : ce que fait un chauffeur sans prévision (= méthode naïve) ;
- oracle : le meilleur jour, connu à l'avance — le gain maximal possible.

Flotte type : 50 poids lourds × 30 000 L de gazole par an (≈ 100 000 km à 30 L/100 km).
"""

from __future__ import annotations

import polars as pl

LITRES_PAR_AN = 50 * 30_000


def simuler(res: pl.DataFrame, methodes: list[str]) -> pl.DataFrame:
    """res : une ligne par (station, origine, h) avec y0, y et une colonne par méthode."""
    base = res.select("station_id", "origine", "y0").unique()
    jour0 = base.with_columns(pl.lit(0).alias("h"), pl.col("y0").alias("y"), *[pl.col("y0").alias(m) for m in methodes])
    tout = pl.concat([jour0.select(["station_id", "origine", "h", "y0", "y", *methodes]),
                      res.select(["station_id", "origine", "h", "y0", "y", *methodes]).with_columns(pl.col("h").cast(pl.Int32))],
                     how="vertical_relaxed")
    lignes = []
    paye_oracle = tout.group_by("station_id", "origine").agg(pl.col("y").min().alias("p"), pl.col("y0").first())
    lignes.append(("Oracle (meilleur jour connu d'avance)", paye_oracle))
    for m in methodes:
        choix = (
            tout.sort("h").group_by("station_id", "origine")
            .agg(pl.col("y").sort_by(pl.col(m), "h").first().alias("p"), pl.col("y0").first())
        )
        lignes.append((m, choix))
    out = []
    for nom, d in lignes:
        gain = (d["y0"] - d["p"]).mean()  # €/L économisés par rapport à « aujourd'hui »
        out.append({"methode": nom, "gain_cts_litre": round(gain * 100, 2), "gain_eur_an": round(gain * LITRES_PAR_AN)})
    return pl.DataFrame(out)

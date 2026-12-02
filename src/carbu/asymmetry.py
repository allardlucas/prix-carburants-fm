"""Effet « fusée et plume » : les hausses du pétrole passent-elles plus vite à la pompe
que les baisses ?

Méthode (classique en économie de l'énergie) : on explique la variation quotidienne
du prix médian national à la pompe par les variations passées du Brent (en €/L),
en séparant les hausses et les baisses du Brent :

    Δpompe(t) = Σ_k  a_k · hausse_brent(t-k)  +  Σ_k  b_k · baisse_brent(t-k)  + bruit

La somme cumulée des a_k (resp. b_k) donne la part d'une hausse (resp. baisse) de
1 centime du Brent répercutée à la pompe après k jours. Si les hausses montent plus
vite que les baisses, c'est la fusée et la plume.

Puis on pose la même question aux modèles : quand le Brent a monté ou baissé sur les
14 derniers jours, quelle variation prévoient-ils à 7 jours ?
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from carbu.evaluate import marches_quotidiens

DATA = Path("data")
LAGS = 42


def serie_nationale(carburant: str) -> pl.DataFrame:
    df = pl.read_parquet(DATA / f"quotidien_{carburant.lower()}.parquet")
    nat = df.group_by("date").agg(pl.col("prix").median().alias("pompe")).sort("date")
    return nat.join(marches_quotidiens(nat["date"].min(), nat["date"].max()), on="date").drop_nulls()


def repercussion(carburant: str) -> pl.DataFrame:
    """Part cumulée d'une hausse / baisse d'1 c€/L du Brent répercutée après k jours."""
    nat = serie_nationale(carburant)
    dp = np.diff(nat["pompe"].to_numpy())
    db = np.diff(nat["brent_l"].to_numpy())
    up, down = np.maximum(db, 0), np.minimum(db, 0)
    n = len(dp)
    X = [np.ones(n - LAGS)]
    for k in range(LAGS + 1):
        X.append(up[LAGS - k : n - k])
    for k in range(LAGS + 1):
        X.append(down[LAGS - k : n - k])
    X = np.column_stack(X)
    coef, *_ = np.linalg.lstsq(X, dp[LAGS:], rcond=None)
    a, b = coef[1 : LAGS + 2], coef[LAGS + 2 :]
    return pl.DataFrame({"jours": np.arange(LAGS + 1), "hausse": np.cumsum(a), "baisse": np.cumsum(b)})


def delai(courbe: pl.DataFrame, col: str, part: float) -> int | None:
    """Premier jour où la part répercutée atteint `part` de la répercussion finale."""
    finale = courbe[col][-1]
    ok = courbe.filter(pl.col(col) >= part * finale)
    return int(ok["jours"][0]) if ok.height else None


def resume(carburant: str) -> dict:
    c = repercussion(carburant)
    return {
        "carburant": carburant,
        "repercussion_finale_hausse": round(c["hausse"][-1], 2),
        "repercussion_finale_baisse": round(c["baisse"][-1], 2),
        **{f"jours_{int(p * 100)}%_{s}": delai(c, s, p) for s in ("hausse", "baisse") for p in (0.5, 0.8)},
        "part_a_7j_hausse": round(c["hausse"][7] / c["hausse"][-1], 2),
        "part_a_7j_baisse": round(c["baisse"][7] / c["baisse"][-1], 2),
    }


def asymetrie_modeles(carburant: str, methodes: tuple[str, ...]) -> pl.DataFrame:
    """Variation à 7 jours (réelle et prévue) selon la variation du Brent sur 14 jours.

    Pente = centimes de variation à la pompe sur 7 jours, par centime de variation du
    Brent sur les 14 jours précédents, séparément quand le Brent monte et quand il baisse.
    """
    from carbu.forecast import charger

    bt = pl.read_parquet(DATA / f"backtest_{carburant.lower()}.parquet")
    nat = serie_nationale(carburant).select(
        pl.col("date").alias("origine"), (pl.col("brent_l") - pl.col("brent_l").shift(14)).alias("db14")
    )
    j = bt.join(charger(carburant), on=["station_id", "origine", "h"]).filter(pl.col("h") == 7).join(nat, on="origine")
    # médiane par origine pour ne garder que le mouvement d'ensemble
    agg = j.group_by("origine").agg(
        pl.col("db14").first(),
        *[(pl.col(m) - pl.col("y0")).median().alias(m) for m in ("y", *methodes)],
    )
    lignes = []
    for m in ("y", *methodes):
        for sens, filtre in (("hausse", pl.col("db14") > 0), ("baisse", pl.col("db14") < 0)):
            d = agg.filter(filtre)
            x, yv = d["db14"].to_numpy(), d[m].to_numpy()
            pente = float((x @ yv) / (x @ x))  # régression sans constante
            lignes.append({"methode": "réel" if m == "y" else m, "sens": sens, "pente": round(pente, 3), "n": d.height})
    return pl.DataFrame(lignes).pivot(on="sens", index="methode", values="pente")

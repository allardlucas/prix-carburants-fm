"""La station trop chère : trois juges pour repérer un prix anormal.

« Anormal » se dit toujours par rapport à quelque chose. On compare trois références,
de la plus simple à la plus savante :

1. Les voisines : écart du prix de la station à la médiane des stations situées à
   moins de RAYON_KM, le même jour. Anormal si l'écart dépasse un seuil fixe.
2. Son propre passé : on suit le même écart aux voisines, mais on le compare à
   l'écart habituel de la station (médiane glissante sur 90 jours, dispersion
   mesurée par l'écart absolu médian). Une station d'autoroute toujours chère
   n'est plus « anormale » : seule une dérive par rapport à ses habitudes l'est.
3. Le foundation model : Timestral prévoit l'écart aux voisines à 1-7 jours, avec
   un intervalle ; anormal si le prix observé sort de l'intervalle.

Pour comparer les juges honnêtement, il faut connaître la vérité. On l'obtient en
injectant de fausses anomalies dans des données réelles (une station qui monte de
quelques centimes pendant une semaine sans que ses voisines suivent) et on mesure :
- le rappel : part des anomalies injectées repérées ;
- les fausses alertes : alertes par station et par mois sur les données non modifiées.
Chaque juge a un seuil ; on règle tous les juges au même budget de fausses alertes
(par exemple une par station et par trimestre) et on compare leur rappel.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("data")
RAYON_KM = 10
MIN_VOISINES = 3
DEBUT_TEST = date(2025, 1, 6)
FENETRE_HIST = 90  # jours d'historique pour « l'écart habituel »


# --------------------------------------------------------------------------- voisines
def stations() -> pl.DataFrame:
    """Dernière position connue de chaque station et type de route (R ou A)."""
    return (
        pl.scan_parquet(DATA / "prix" / "stations_*.parquet")
        .drop_nulls(["lat", "lon"])
        .filter(pl.col("lat").is_between(41, 52) & pl.col("lon").is_between(-5.5, 10))  # métropole
        .group_by("station_id")
        .agg(pl.col("lat", "lon", "pop", "cp", "ville").last())
        .collect()
    )


def voisines(ids: list[int], rayon_km: float = RAYON_KM) -> pl.DataFrame:
    """Paires (station, voisine) à moins de rayon_km, à vol d'oiseau."""
    st = stations().filter(pl.col("station_id").is_in(ids)).sort("station_id")
    lat, lon = np.radians(st["lat"].to_numpy()), np.radians(st["lon"].to_numpy())
    sid = st["station_id"].to_numpy()
    paires = []
    for i in range(len(sid)):  # haversine, ligne par ligne pour rester léger en mémoire
        d = 6371 * 2 * np.arcsin(np.sqrt(
            np.sin((lat - lat[i]) / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin((lon - lon[i]) / 2) ** 2
        ))
        j = np.nonzero((d < rayon_km) & (np.arange(len(sid)) != i))[0]
        paires.append(np.stack([np.full(len(j), sid[i]), sid[j], d[j]], axis=1))
    p = np.concatenate(paires)
    return pl.DataFrame({"station_id": p[:, 0].astype(np.uint32), "voisine": p[:, 1].astype(np.uint32), "km": p[:, 2]})


def ecart_voisines(serie: pl.DataFrame, paires: pl.DataFrame) -> pl.DataFrame:
    """Ajoute la médiane des voisines du jour et l'écart (€/L) de la station à cette médiane."""
    prix_v = serie.select(pl.col("station_id").alias("voisine"), "date", pl.col("prix").alias("pv"))
    med = (
        paires.select("station_id", "voisine")
        .join(prix_v, on="voisine")
        .drop_nulls("pv")
        .group_by("station_id", "date")
        .agg(pl.col("pv").median().alias("med_voisines"), pl.len().alias("n_voisines"))
        .filter(pl.col("n_voisines") >= MIN_VOISINES)
    )
    return (
        serie.join(med, on=["station_id", "date"])
        .with_columns((pl.col("prix") - pl.col("med_voisines")).alias("ecart"))
        .sort("station_id", "date")
    )


# --------------------------------------------------------------------------- les juges
def juge_voisines(df: pl.DataFrame) -> pl.Expr:
    """Score = écart aux voisines (€/L). Alerte si score > seuil."""
    return pl.col("ecart").alias("score_voisines")


def juge_passe(df: pl.DataFrame) -> pl.DataFrame:
    """Score = (écart du jour − écart habituel) / dispersion habituelle.

    L'habitude est mesurée sur les FENETRE_HIST jours précédents, en excluant les
    7 derniers pour qu'une anomalie en cours ne contamine pas sa propre référence.
    """
    hist = pl.col("ecart").shift(7).over("station_id")
    med = hist.rolling_median(FENETRE_HIST, min_samples=60).over("station_id")
    df = df.with_columns(med.alias("ecart_habituel"))
    mad = (
        (pl.col("ecart").shift(7) - pl.col("ecart_habituel")).abs()
        .rolling_median(FENETRE_HIST, min_samples=60).over("station_id")
    )
    return df.with_columns(
        ((pl.col("ecart") - pl.col("ecart_habituel")) / pl.max_horizontal(mad, pl.lit(0.002))).alias("score_passe")
    )


# --------------------------------------------------------------------------- injection
def injecter(
    df: pl.DataFrame, n: int, tailles_cts: tuple[float, ...] = (3, 5, 8, 12), duree: int = 7, graine: int = 0
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Ajoute n hausses artificielles (+taille pendant `duree` jours) à des stations au hasard.

    Seul le prix de la station bouge : la médiane de ses voisines, déjà calculée, reste
    celle du marché réel. Renvoie (données modifiées, liste des anomalies).
    """
    rng = np.random.default_rng(graine)
    test = df.filter(pl.col("date") >= DEBUT_TEST + timedelta(days=FENETRE_HIST))
    ids = test["station_id"].unique().to_numpy()
    jours = test["date"].unique().sort().to_list()[: -duree]
    anomalies = pl.DataFrame({
        "station_id": rng.choice(ids, n).astype(np.uint32),
        "debut": [jours[i] for i in rng.integers(0, len(jours), n)],
        "taille": rng.choice(np.array(tailles_cts) / 100, n),
    }).unique(["station_id", "debut"]).with_row_index("anomalie")
    jours_ano = (
        anomalies.with_columns(pl.date_ranges("debut", pl.col("debut") + timedelta(days=duree - 1)).alias("date"))
        .explode("date")
        .select("station_id", "date", "anomalie", "taille")
        .unique(["station_id", "date"], keep="first", maintain_order=True)  # deux anomalies qui se chevauchent
    )
    modif = (
        df.join(jours_ano, on=["station_id", "date"], how="left")
        .with_columns(
            (pl.col("prix") + pl.col("taille").fill_null(0)).alias("prix"),
            (pl.col("ecart") + pl.col("taille").fill_null(0)).alias("ecart"),
        )
    )
    return modif, anomalies


def seuil_pour_budget(scores: pl.Series, alertes_par_station_mois: float, n_station_jours: int, n_stations: int) -> float:
    """Seuil tel que le nombre d'alertes (score > seuil) respecte le budget fixé."""
    mois = n_station_jours / n_stations / 30.4
    k = int(alertes_par_station_mois * n_stations * mois)
    return float(scores.drop_nulls().sort(descending=True)[k]) if k < scores.drop_nulls().len() else float("-inf")


def evaluer(propre: pl.DataFrame, modif: pl.DataFrame, anomalies: pl.DataFrame, scores: list[str],
            budgets: tuple[float, ...] = (1 / 12, 1 / 3, 1.0)) -> pl.DataFrame:
    """Rappel de chaque juge, à budget de fausses alertes égal.

    Le seuil est fixé sur les données propres (ce qu'on observerait en production
    sans anomalie connue) ; le rappel est mesuré sur les données modifiées.
    Une anomalie est repérée si le juge alerte au moins un de ses jours.
    """
    n_sj = propre.height
    n_st = propre["station_id"].n_unique()
    lignes = []
    for s in scores:
        for b in budgets:
            seuil = seuil_pour_budget(propre[s], b, n_sj, n_st)
            rep = (
                modif.filter(pl.col("anomalie").is_not_null())
                .group_by("anomalie", "taille")
                .agg((pl.col(s) > seuil).any().alias("vu"))
            )
            par_taille = rep.group_by("taille").agg(pl.col("vu").mean()).sort("taille")
            ligne = {"juge": s, "fausses_alertes_station_mois": round(b, 3), "seuil": round(seuil, 4),
                     "rappel": round(rep["vu"].mean(), 3)}
            ligne |= {f"+{int(round(t * 100))} cts": round(v, 3) for t, v in par_taille.iter_rows()}
            lignes.append(ligne)
    return pl.DataFrame(lignes)


# --------------------------------------------------------------------------- juge n° 3
CONTEXTE_FM = 180
H_FM = 7
NIVEAUX = (0.05, 0.5, 0.95)


def previsions_fm(df: pl.DataFrame, modele=None, pas_jours: int = 7) -> pl.DataFrame:
    """Timestral prévoit l'écart aux voisines de chaque station, à 1-7 jours.

    Une origine par semaine : chaque jour du test est couvert par la prévision de
    l'origine la plus récente (h = 1 à 7). On garde la médiane et l'intervalle à 90 %.
    Prévoir l'écart plutôt que le prix retire les mouvements de marché, que toutes
    les stations subissent ensemble et qui ne sont pas des anomalies.
    """
    if modele is None:
        import os

        import torch
        from timestral import TimestralForecaster

        torch.set_num_threads(os.cpu_count() or 4)
        modele = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    large = df.pivot(on="station_id", index="date", values="ecart").sort("date")
    dates = large["date"].to_list()
    ids = [int(c) for c in large.columns[1:]]
    x_tout = large.drop("date").to_numpy().T.astype(np.float32)  # NaN = jour manquant
    origines = [d for d in dates[CONTEXTE_FM:-1:pas_jours] if d >= DEBUT_TEST]
    sorties = []
    for o in origines:
        i = dates.index(o)
        x = x_tout[:, i - CONTEXTE_FM + 1 : i + 1]
        ok = np.isfinite(x).mean(axis=1) > 0.8
        f = modele.forecast(x[ok], H_FM, clip_nonnegative=False)
        q = np.stack([f.quantile(n).reshape(-1, H_FM).cpu().numpy() for n in NIVEAUX], axis=-1)  # (B, H, 3)
        n_ok = int(ok.sum())
        sorties.append(pl.DataFrame({
            "station_id": np.repeat(np.array(ids)[ok], H_FM).astype(np.uint32),
            "date": pl.Series([o + timedelta(days=h) for h in range(1, H_FM + 1)] * n_ok, dtype=pl.Date),
            "q05": q[..., 0].reshape(-1), "q50": q[..., 1].reshape(-1), "q95": q[..., 2].reshape(-1),
        }))
    return pl.concat(sorties)


def juge_fm(df: pl.DataFrame, prev: pl.DataFrame) -> pl.DataFrame:
    """Score = dépassement de la médiane prévue, en demi-largeurs d'intervalle.

    score > 1 : le prix sort de l'intervalle à 90 % par le haut.
    """
    return df.join(prev, on=["station_id", "date"], how="left").with_columns(
        ((pl.col("ecart") - pl.col("q50")) / pl.max_horizontal(pl.col("q95") - pl.col("q50"), pl.lit(0.002)))
        .alias("score_fm")
    )


# --------------------------------------------------------------------------- banc d'essai
def preparer(carburant: str = "Gazole") -> Path:
    """Écart de chaque station à ses voisines, tous les jours (≈ 10 s)."""
    out = DATA / f"ecart_{carburant.lower()}.parquet"
    if not out.exists():
        s = pl.read_parquet(DATA / f"quotidien_{carburant.lower()}.parquet").drop_nulls("prix")
        ecart_voisines(s, voisines(s["station_id"].unique().to_list())).write_parquet(out)
    return out


def banc_essai(carburant: str = "Gazole", n_stations: int = 500, n_anomalies: int = 1000, fm: bool = True) -> pl.DataFrame:
    """Injecte des anomalies, applique les trois juges, mesure rappel et fausses alertes.

    Les prévisions du foundation model (~15 min par passe sur 4 CPU) sont mises en
    cache dans data/anomalies/ : une passe sur les données propres, une sur les
    données avec anomalies.
    """
    df = pl.read_parquet(preparer(carburant))
    ids = df["station_id"].unique().sort().sample(n_stations, seed=42)
    df = df.filter(pl.col("station_id").is_in(ids.implode()))
    modif, ano = injecter(df, n_anomalies)
    debut_eval = DEBUT_TEST + timedelta(days=FENETRE_HIST)
    scores = ["score_voisines", "score_passe"]

    def juger(d: pl.DataFrame, nom: str) -> pl.DataFrame:
        d = juge_passe(d.with_columns(juge_voisines(d)))
        if fm:
            cache = DATA / "anomalies" / f"fm_{carburant.lower()}_{nom}.parquet"
            if not cache.exists():
                cache.parent.mkdir(parents=True, exist_ok=True)
                previsions_fm(d).write_parquet(cache)
            d = juge_fm(d, pl.read_parquet(cache))
        return d.filter(pl.col("date") >= debut_eval)

    propre, avec = juger(df, "propre"), juger(modif, "injecte")
    if fm:
        scores.append("score_fm")
        avec = avec.drop_nulls("score_fm")
        propre = propre.drop_nulls("score_fm")
    propre.write_parquet(DATA / "anomalies" / f"scores_{carburant.lower()}.parquet") if fm else None
    return evaluer(propre, avec, ano, scores)

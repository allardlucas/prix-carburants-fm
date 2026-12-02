"""Téléchargement et mise à plat des données ouvertes.

Sources :
- Prix par station : flux officiel prix-carburants.gouv.fr (donnees.roulez-eco.fr),
  archives annuelles XML depuis 2007. Licence Ouverte Etalab 2.0.
- Brent (USD/baril) : FRED, série DCOILBRENTEU.
- EUR/USD : Banque centrale européenne, taux de référence quotidien.

Sortie : des fichiers Parquet dans data/, un par année pour les prix.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import polars as pl
from lxml import etree

DATA = Path("data")
PRIX_URL = "https://donnees.roulez-eco.fr/opendata/annee/{year}"
BRENT_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU"
EURUSD_URL = (
    "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
    "?format=csvdata&startPeriod=2007-01-01"
)


def _download(url: str) -> bytes:
    with httpx.Client(follow_redirects=True, timeout=300) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.content


def parse_annual_xml(xml: io.BufferedIOBase) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Lit un fichier annuel en streaming (≈ 300 Mo) sans tout charger en mémoire.

    Renvoie (prix, stations) :
    - prix : une ligne par changement de prix (station, carburant, horodatage, prix en €/L)
    - stations : position, code postal, type de route (R = route, A = autoroute)
    """
    prix_rows: list[tuple] = []
    stations: list[tuple] = []
    for _, pdv in etree.iterparse(xml, tag="pdv", encoding="ISO-8859-1"):
        sid = int(pdv.get("id"))
        lat, lon = pdv.get("latitude"), pdv.get("longitude")
        stations.append(
            (
                sid,
                float(lat) / 1e5 if lat else None,  # coordonnées publiées × 100 000
                float(lon) / 1e5 if lon else None,
                pdv.get("cp"),
                pdv.get("pop"),
                (pdv.findtext("ville") or "").strip(),
            )
        )
        for p in pdv.iterfind("prix"):
            valeur = p.get("valeur")
            if valeur is None:
                continue
            v = float(valeur)
            # Avant 2022, les prix sont publiés en millièmes d'euro (1706 = 1,706 €)
            prix_rows.append((sid, p.get("nom"), p.get("maj"), v / 1000 if v > 100 else v))
        pdv.clear()  # libère la mémoire au fil de l'eau

    prix = pl.DataFrame(
        prix_rows, schema=["station_id", "carburant", "maj", "prix"], orient="row"
    ).with_columns(pl.col("maj").str.to_datetime(strict=False))
    st = pl.DataFrame(
        stations,
        schema=["station_id", "lat", "lon", "cp", "pop", "ville"],
        orient="row",
    )
    return prix, st


def ingest_year(year: int) -> Path:
    out = DATA / "prix" / f"{year}.parquet"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = _download(PRIX_URL.format(year=year))
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = next(n for n in z.namelist() if n.endswith(".xml"))
        with z.open(name) as f:
            prix, st = parse_annual_xml(f)
    prix.write_parquet(out)
    st.write_parquet(DATA / "prix" / f"stations_{year}.parquet")
    return out


def ingest_marches() -> Path:
    """Brent en USD et taux EUR/USD, puis Brent converti en €/baril."""
    out = DATA / "marches.parquet"
    DATA.mkdir(exist_ok=True)
    brent = (
        pl.read_csv(io.BytesIO(_download(BRENT_URL)), null_values=["."])
        .rename({"observation_date": "date", "DCOILBRENTEU": "brent_usd"})
        .with_columns(pl.col("date").str.to_date())
    )
    eurusd = (
        pl.read_csv(io.BytesIO(_download(EURUSD_URL)))
        .select(pl.col("TIME_PERIOD").str.to_date().alias("date"), pl.col("OBS_VALUE").alias("eurusd"))
    )
    marches = (
        brent.join(eurusd, on="date", how="full", coalesce=True)
        .sort("date")
        .with_columns(pl.col("brent_usd", "eurusd").forward_fill())
        .with_columns((pl.col("brent_usd") / pl.col("eurusd")).alias("brent_eur"))
        .drop_nulls()
    )
    marches.write_parquet(out)
    return out

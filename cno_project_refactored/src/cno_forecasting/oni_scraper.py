"""Scraper for NOAA Oceanic Niño Index data."""

from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

SEASON_TO_MONTH = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12,
}


def scrape_oni_with_bs4(url: str = ONI_URL) -> pd.DataFrame:
    """Scrape NOAA ONI data using BeautifulSoup.

    Parameters
    ----------
    url:
        NOAA ONI text endpoint.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing date, season, year, month, total, and oni columns.
    """
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    rows = []
    for line in soup.get_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 4:
            continue

        season, year, total, anomaly = parts
        if season not in SEASON_TO_MONTH:
            continue

        rows.append(
            {
                "season": season,
                "year": int(year),
                "month": SEASON_TO_MONTH[season],
                "total": float(total),
                "oni": float(anomaly),
            }
        )

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" + df["month"].astype(str) + "-01",
        errors="coerce",
    )
    return (
        df[["date", "season", "year", "month", "total", "oni"]]
        .sort_values("date")
        .reset_index(drop=True)
    )


from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def save_oni_data(output_path: str = "datasets/oni_monthly.csv") -> pd.DataFrame:
    """Scrape and save NOAA ONI data."""
    df = scrape_oni_with_bs4()

    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    oni_df = save_oni_data()
    print(oni_df.head())

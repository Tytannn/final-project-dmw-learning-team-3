"""Command-line entry point for scraping NOAA ONI data."""

from cno_forecasting.oni_scraper import save_oni_data


def main() -> None:
    """Scrape ONI data and save it to datasets/oni_monthly.csv."""
    oni_df = save_oni_data("datasets/oni_monthly.csv")
    print(oni_df.head())
    print("Saved ONI data to datasets/oni_monthly.csv")


if __name__ == "__main__":
    main()

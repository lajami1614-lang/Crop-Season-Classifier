import pandas as pd

def get_season(month):
    if 6 <= month <= 10:
        return "Kharif"
    if month in (4, 5):
        return "Zaid"
    return "Rabi"

df = pd.read_csv("data/raw.csv", parse_dates=["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

monthly = (
    df.groupby(["city", "year", "month"], as_index=False)
    .agg(
        temp_mean=("T2M", "mean"),
        temp_max=("T2M_MAX", "max"),
        temp_min=("T2M_MIN", "min"),
        rain_total=("PRECTOTCORR", "sum"),
        humidity_mean=("RH2M", "mean"),
    )
)
monthly["season"] = monthly["month"].map(get_season)
monthly = monthly.drop(columns=["month"])
monthly.to_csv("data/monthly.csv", index=False)
print(f"Saved {len(monthly)} rows to data/monthly.csv")

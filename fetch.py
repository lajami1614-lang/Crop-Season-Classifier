from pathlib import Path
import pandas as pd
import requests

CITIES = {
    "Nagpur": (21.1458, 79.0882),
    "Pune": (18.5204, 73.8567),
    "Indore": (22.7196, 75.8577),
    "Lucknow": (26.8467, 80.9462),
    "Ludhiana": (30.9010, 75.8573),
    "Jaipur": (26.9124, 75.7873),
}
PARAMS = ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M"]
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

rows = []
for city, (lat, lon) in CITIES.items():
    r = requests.get(URL, params={
        "parameters": ",".join(PARAMS),
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": "20050101",
        "end": "20241231",
        "format": "JSON",
    }, timeout=60)
    r.raise_for_status()
    data = r.json()["properties"]["parameter"]
    dates = sorted(data[PARAMS[0]].keys())
    for d in dates:
        row = {"city": city, "date": d}
        for p in PARAMS:
            val = data[p][d]
            row[p] = pd.NA if val == -999 else val
        rows.append(row)

Path("data").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("data/raw.csv", index=False)
print(f"Saved {len(rows)} rows to data/raw.csv")

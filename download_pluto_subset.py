import urllib.parse
import urllib.request
from pathlib import Path


BASE_URL = "https://data.cityofnewyork.us/resource/64uk-42ks.csv"
OUTPUT_PATH = Path("pluto_subset.csv")
COLUMNS = [
    "borough",
    "block",
    "lot",
    "bbl",
    "address",
    "zipcode",
    "latitude",
    "longitude",
    "yearbuilt",
    "yearalter1",
    "yearalter2",
    "numfloors",
    "unitsres",
    "unitstotal",
    "lotarea",
    "bldgarea",
    "landuse",
    "bldgclass",
]


def main() -> None:
    if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 1024:
        print(f"skip existing file {OUTPUT_PATH}")
        return

    params = {
        "$select": ",".join(COLUMNS),
        "$limit": "2000000",
    }
    url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"
    temp_path = OUTPUT_PATH.with_suffix(".csv.part")

    with urllib.request.urlopen(url) as response, temp_path.open("wb") as out_file:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out_file.write(chunk)

    temp_path.replace(OUTPUT_PATH)
    print(f"downloaded {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

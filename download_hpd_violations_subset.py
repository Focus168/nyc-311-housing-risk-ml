import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = "https://data.cityofnewyork.us/resource/wvxf-dwi5.csv"
OUTPUT_PATH = Path("hpd_violations_subset.csv")

COLUMNS = [
    "violationid",
    "buildingid",
    "registrationid",
    "boroid",
    "boro",
    "block",
    "lot",
    "housenumber",
    "streetname",
    "zip",
    "apartment",
    "class",
    "inspectiondate",
    "approveddate",
    "novissueddate",
    "currentstatusid",
    "currentstatus",
    "currentstatusdate",
    "novid",
    "ordernumber",
    "novdescription",
]

LIMIT = 50000


def download_page(offset: int) -> bytes:
    params = {
        "$select": ",".join(COLUMNS),
        "$limit": str(LIMIT),
        "$offset": str(offset),
        "$where": "inspectiondate between '2021-01-01T00:00:00' and '2025-12-31T23:59:59'",
    }
    url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"

    with urllib.request.urlopen(url) as response:
        return response.read()


def main() -> None:
    if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 1024:
        print(f"skip existing file {OUTPUT_PATH}")
        return

    temp_path = OUTPUT_PATH.with_suffix(".csv.part")

    offset = 0
    first_page = True
    total_bytes = 0

    with temp_path.open("wb") as out_file:
        while True:
            print(f"downloading offset={offset}")
            data = download_page(offset)

            if not data or len(data.strip()) == 0:
                break

            lines = data.splitlines()

            if len(lines) <= 1:
                break

            if first_page:
                out_file.write(data)
                first_page = False
            else:
                # skip header line for later pages
                out_file.write(b"\n" + b"\n".join(lines[1:]))

            total_bytes += len(data)
            offset += LIMIT

            if len(lines) - 1 < LIMIT:
                break

    temp_path.replace(OUTPUT_PATH)
    print(f"downloaded {OUTPUT_PATH}, bytes={total_bytes}")


if __name__ == "__main__":
    main()
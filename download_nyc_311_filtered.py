import csv
import time
import urllib.parse
import urllib.request
from pathlib import Path


BASE_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
OUTPUT_DIR = Path("nyc_311_filtered")
PAGE_SIZE = 50000

# Keep the schema tight so the export stays much smaller than the full dataset.
COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "agency_name",
    "complaint_type",
    "descriptor",
    "descriptor_2",
    "location_type",
    "status",
    "due_date",
    "resolution_description",
    "resolution_action_updated_date",
    "incident_zip",
    "borough",
    "incident_address",
    "street_name",
    "address_type",
    "city",
    "bbl",
    "latitude",
    "longitude",
]

COMPLAINT_TYPES = [
    "HEAT/HOT WATER",
    "Water System",
]

YEARS = list(range(2020, 2027))
EXPECTED_COUNTS = {
    2020: 215581,
    2021: 255022,
    2022: 327573,
    2023: 283146,
    2024: 330539,
    2025: 393464,
}


def count_existing_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size <= 1024:
        return 0

    with path.open("r", newline="", encoding="utf-8") as in_file:
        reader = csv.reader(in_file)
        next(reader, None)
        return sum(1 for _ in reader)


def has_expected_header(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 1024:
        return False

    with path.open("r", newline="", encoding="utf-8") as in_file:
        reader = csv.reader(in_file)
        header = next(reader, [])
    return header == COLUMNS


def build_url(year: int, offset: int) -> str:
    select = ",".join(COLUMNS)
    complaint_list = ",".join(f"'{value}'" for value in COMPLAINT_TYPES)
    where = (
        f"created_date >= '{year}-01-01T00:00:00' AND "
        f"created_date < '{year + 1}-01-01T00:00:00' AND "
        f"complaint_type IN ({complaint_list})"
    )
    params = {
        "$select": select,
        "$where": where,
        "$order": "created_date ASC",
        "$limit": str(PAGE_SIZE),
        "$offset": str(offset),
    }
    return f"{BASE_URL}?{urllib.parse.urlencode(params)}"


def download_year(year: int) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"nyc_311_{year}.csv"
    expected_rows = EXPECTED_COUNTS.get(year)
    existing_rows = count_existing_rows(output_path)
    if (
        expected_rows is not None
        and existing_rows == expected_rows
        and has_expected_header(output_path)
    ):
        print(f"{year}: skip verified file {output_path.name}")
        return

    temp_path = output_path.with_suffix(".csv.part")
    wrote_header = False
    offset = 0

    with temp_path.open("w", newline="", encoding="utf-8") as out_file:
        writer = None

        while True:
            url = build_url(year, offset)
            with urllib.request.urlopen(url) as response:
                text = response.read().decode("utf-8")

            rows = list(csv.reader(text.splitlines()))
            if not rows:
                break

            if len(rows) == 1 and rows[0] == []:
                break

            header, data_rows = rows[0], rows[1:]
            if writer is None:
                writer = csv.writer(out_file)
            if not wrote_header:
                writer.writerow(header)
                wrote_header = True

            if not data_rows:
                break

            writer.writerows(data_rows)
            print(f"{year}: downloaded {offset + len(data_rows)} rows")

            if len(data_rows) < PAGE_SIZE:
                break

            offset += PAGE_SIZE
            time.sleep(0.2)

    temp_path.replace(output_path)


def main() -> None:
    for year in YEARS:
        download_year(year)


if __name__ == "__main__":
    main()

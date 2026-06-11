import csv
import sys
from pathlib import Path

INPUT_DIR = Path("nyc_311_filtered")
OUTPUT_PATH = Path("nyc_311_filtered_deduped.csv")

# Some 311 text fields can exceed the default CSV parser field limit.
csv.field_size_limit(sys.maxsize)


def main() -> None:
    seen = set()
    wrote_header = False
    kept = 0
    dropped = 0

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as out_file:
        writer = None

        for path in sorted(INPUT_DIR.glob("nyc_311_20*.csv")):
            with path.open("r", newline="", encoding="utf-8") as in_file:
                reader = csv.DictReader(in_file)
                if writer is None:
                    fieldnames = reader.fieldnames
                    if fieldnames is None:
                        raise ValueError(f"{path} has no header")

                    if writer is None:
                        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
                        writer.writeheader()
                        wrote_header = True

                for row in reader:
                    key = row["unique_key"]
                    if key in seen:
                        dropped += 1
                        continue
                    seen.add(key)
                    writer.writerow(row)
                    kept += 1

    if not wrote_header:
        raise RuntimeError("No input CSV files found.")

    print(f"kept={kept}")
    print(f"dropped_duplicates={dropped}")
    print(f"output={OUTPUT_PATH}")


if __name__ == "__main__":
    main()

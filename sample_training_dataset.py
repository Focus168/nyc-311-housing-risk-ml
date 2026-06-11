import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path.cwd()
SEARCH_ROOTS = [ROOT, ROOT.parent]
INPUT = Path("training_dataset_joined.csv")
OUTPUT = Path("training_dataset_sampled.csv")
SAMPLE_PER_YEAR = 750


def resolve_input(path: Path) -> Path:
    for base in SEARCH_ROOTS:
        candidate = base / path.name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(path.name)


def main() -> None:
    input_path = resolve_input(INPUT)
    rows_by_year: dict[str, list[dict[str, str]]] = defaultdict(list)
    fieldnames: list[str] | None = None

    with input_path.open("r", encoding="utf-8", newline="") as in_file:
        reader = csv.DictReader(in_file)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise RuntimeError("Input file has no header.")

        for row in reader:
            year = row["created_date"][:4]
            rows_by_year[year].append(row)

    sampled_rows: list[dict[str, str]] = []

    for year in sorted(rows_by_year):
        rows = sorted(rows_by_year[year], key=lambda row: row["created_date"])
        k = min(SAMPLE_PER_YEAR, len(rows))
        if k == len(rows):
            sampled = rows
        else:
            # Keep the sample spread across the full year while preserving time order.
            step = len(rows) / k
            indices = [min(int(i * step), len(rows) - 1) for i in range(k)]
            sampled = [rows[idx] for idx in indices]
        sampled_rows.extend(sampled)
        print(f"{year}: total={len(rows)}, sampled={k}")

    sampled_rows.sort(key=lambda row: row["created_date"])

    with OUTPUT.open("w", encoding="utf-8", newline="") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sampled_rows)

    print(f"input={input_path}")
    print(f"output={OUTPUT}")
    print(f"total_sampled_rows={len(sampled_rows)}")


if __name__ == "__main__":
    main()

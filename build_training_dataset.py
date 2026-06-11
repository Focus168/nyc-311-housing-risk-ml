import csv
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(".")
PATH_311 = ROOT / "nyc_311_filtered_deduped.csv"
PATH_PLUTO = ROOT / "pluto_subset.csv"
PATH_HPD = ROOT / "hpd_violations_subset.csv"
PATH_HPD_PART = ROOT / "hpd_violations_subset.csv.part"
OUTPUT = ROOT / "training_dataset_joined.csv"


def normalize_text(value: str) -> str:
    value = (value or "").strip().upper()
    value = re.sub(r"[.,#/]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value


def normalize_zip(value: str) -> str:
    digits = "".join(ch for ch in (value or "") if ch.isdigit())
    return digits[:5]


def normalize_address(value: str) -> str:
    value = normalize_text(value)
    replacements = {
        " STREET": " ST",
        " AVENUE": " AVE",
        " ROAD": " RD",
        " DRIVE": " DR",
        " PLACE": " PL",
        " BOULEVARD": " BLVD",
        " LANE": " LN",
        " COURT": " CT",
        " TERRACE": " TER",
        " PARKWAY": " PKWY",
        " NORTH": " N",
        " SOUTH": " S",
        " EAST": " E",
        " WEST": " W",
    }
    for src, dst in replacements.items():
        if value.endswith(src):
            value = value[: -len(src)] + dst
    return value


def pluto_join_key(address: str, zipcode: str) -> tuple[str, str]:
    return normalize_address(address), normalize_zip(zipcode)


def hpd_join_key(house_number: str, street_name: str, zipcode: str) -> tuple[str, str]:
    address = f"{house_number} {street_name}".strip()
    return normalize_address(address), normalize_zip(zipcode)


def load_pluto_index() -> dict[tuple[str, str], dict]:
    index: dict[tuple[str, str], dict] = {}
    with PATH_PLUTO.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = pluto_join_key(row["address"], row["zipcode"])
            if key == ("", ""):
                continue
            index[key] = row
    return index


def load_hpd_counts(pluto_index: dict[tuple[str, str], dict]) -> dict[tuple[str, str], dict]:
    hpd_path = PATH_HPD if PATH_HPD.exists() else PATH_HPD_PART
    counts: dict[tuple[str, str], dict] = defaultdict(lambda: {
        "hpd_violation_count": 0,
        "hpd_class_c_count": 0,
        "hpd_open_count": 0,
    })

    with hpd_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = hpd_join_key(row["housenumber"], row["streetname"], row["zip"])
            pluto = pluto_index.get(key)
            if not pluto:
                continue

            block_lot = (pluto["block"], pluto["lot"])
            counts[block_lot]["hpd_violation_count"] += 1
            if row.get("class") == "C":
                counts[block_lot]["hpd_class_c_count"] += 1
            if (row.get("currentstatus") or "").strip().upper() == "OPEN":
                counts[block_lot]["hpd_open_count"] += 1
    return counts


def build_training_dataset() -> None:
    pluto_index = load_pluto_index()
    hpd_counts = load_hpd_counts(pluto_index)

    fieldnames = [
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
        "source_bbl",
        "latitude",
        "longitude",
        "pluto_block",
        "pluto_lot",
        "pluto_bbl",
        "pluto_yearbuilt",
        "pluto_numfloors",
        "pluto_unitsres",
        "pluto_unitstotal",
        "pluto_lotarea",
        "pluto_bldgarea",
        "pluto_landuse",
        "pluto_bldgclass",
        "label_has_hpd_violation",
        "label_has_class_c_violation",
    ]

    matched = 0
    total = 0

    with PATH_311.open("r", encoding="utf-8", newline="") as in_file, OUTPUT.open(
        "w", encoding="utf-8", newline=""
    ) as out_file:
        reader = csv.DictReader(in_file)
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            total += 1
            join_key = pluto_join_key(row["incident_address"], row["incident_zip"])
            pluto = pluto_index.get(join_key)
            if not pluto:
                continue

            block_lot = (pluto["block"], pluto["lot"])
            hpd = hpd_counts.get(block_lot, {})
            matched += 1

            writer.writerow({
                "unique_key": row["unique_key"],
                "created_date": row["created_date"],
                "closed_date": row["closed_date"],
                "agency": row["agency"],
                "agency_name": row["agency_name"],
                "complaint_type": row["complaint_type"],
                "descriptor": row["descriptor"],
                "descriptor_2": row.get("descriptor_2", ""),
                "location_type": row.get("location_type", ""),
                "status": row["status"],
                "due_date": row.get("due_date", ""),
                "resolution_description": row.get("resolution_description", ""),
                "resolution_action_updated_date": row.get("resolution_action_updated_date", ""),
                "incident_zip": row["incident_zip"],
                "borough": row["borough"],
                "incident_address": row["incident_address"],
                "street_name": row.get("street_name", ""),
                "address_type": row.get("address_type", ""),
                "city": row.get("city", ""),
                "source_bbl": row.get("bbl", ""),
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "pluto_block": pluto["block"],
                "pluto_lot": pluto["lot"],
                "pluto_bbl": pluto["bbl"],
                "pluto_yearbuilt": pluto["yearbuilt"],
                "pluto_numfloors": pluto["numfloors"],
                "pluto_unitsres": pluto["unitsres"],
                "pluto_unitstotal": pluto["unitstotal"],
                "pluto_lotarea": pluto["lotarea"],
                "pluto_bldgarea": pluto["bldgarea"],
                "pluto_landuse": pluto["landuse"],
                "pluto_bldgclass": pluto["bldgclass"],
                "label_has_hpd_violation": int(hpd.get("hpd_violation_count", 0) > 0),
                "label_has_class_c_violation": int(hpd.get("hpd_class_c_count", 0) > 0),
            })

    print(f"total_311_rows={total}")
    print(f"matched_rows={matched}")
    print(f"hpd_source={PATH_HPD if PATH_HPD.exists() else PATH_HPD_PART}")
    print(f"output={OUTPUT}")


if __name__ == "__main__":
    build_training_dataset()

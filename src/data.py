"""Data loading, price parsing, and reproducible cleaning."""
from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "usedCars.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "usedCars_cleaned.csv"


def parse_price(value) -> float:
    """Convert listing-price strings such as '5.75 Lakhs' to INR."""
    if pd.isna(value):
        return float("nan")
    if isinstance(value, (int, float)):
        number = float(value)
        return number if number > 0 else float("nan")
    text = str(value).strip().lower().replace(",", "")
    match = re.search(r"(-?\d+(?:\.\d+)?)", text)
    if not match:
        return float("nan")
    number = float(match.group(1))
    if number <= 0:
        return float("nan")
    if "crore" in text or re.search(r"\bcr\b", text):
        return number * 10_000_000
    if "lakh" in text or "lac" in text or re.search(r"\bl\b", text):
        return number * 100_000
    # The supplied dataset's prices are expressed in Lakhs; numeric values are
    # interpreted as INR only if already numeric, and text without a unit is INR.
    return number


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the source data while keeping the input DataFrame unchanged."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    required = {"Company", "Model", "FuelType", "Kilometer", "ModelYear", "Price", "Owner"}
    missing = required.difference(out.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out["Price_INR"] = out["Price"].map(parse_price)
    out["Kilometer"] = pd.to_numeric(out["Kilometer"], errors="coerce")
    out["ModelYear"] = pd.to_numeric(out["ModelYear"], errors="coerce")
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].astype("string").str.strip()
        out[col] = out[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    out = out.dropna(subset=["Price_INR", "Kilometer", "ModelYear", "Company", "Model"])
    out = out[(out["Price_INR"] > 0) & (out["Kilometer"] >= 0)]
    out = out[out["ModelYear"].between(1980, 2026)]
    out = out.drop_duplicates().reset_index(drop=True)
    return out


def load_clean_data(input_path: str | Path = DEFAULT_INPUT) -> pd.DataFrame:
    raw = pd.read_csv(input_path)
    return clean_data(raw)


def main(input_path: str | Path = DEFAULT_INPUT, output_path: str | Path = DEFAULT_OUTPUT) -> None:
    cleaned = load_clean_data(input_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    print(f"Saved cleaned data: {output_path}")
    print(f"Rows retained: {len(cleaned):,}")
    print(f"Columns: {len(cleaned.columns):,}")
    print(f"Median listing price: ₹{cleaned['Price_INR'].median():,.0f}")

if __name__ == "__main__":
    main()

import pandas as pd
import pytest
from src.data import parse_price, clean_data

@pytest.mark.parametrize("value, expected", [("5.75 Lakhs", 575000), ("4.7 Lakhs", 470000), ("1.2 Crore", 12000000), (None, float("nan"))])
def test_parse_price(value, expected):
    result = parse_price(value)
    if pd.isna(expected):
        assert pd.isna(result)
    else:
        assert result == pytest.approx(expected)

def test_clean_data_does_not_mutate_input():
    raw = pd.DataFrame({"Company":[" A "], "Model":[" M "], "FuelType":["PETROL"], "Kilometer":[100], "ModelYear":[2020], "Price":["5 Lakhs"], "Owner":["1st Owner"]})
    cleaned = clean_data(raw)
    assert raw.loc[0, "Company"] == " A "
    assert cleaned.loc[0, "Company"] == "A"
    assert cleaned.loc[0, "Price_INR"] == 500000

def test_clean_data_drops_invalid_target():
    raw = pd.DataFrame({"Company":["A", "B"], "Model":["M", "N"], "FuelType":["PETROL", "DIESEL"], "Kilometer":[100, 200], "ModelYear":[2020, 2021], "Price":["5 Lakhs", "not available"], "Owner":["1st Owner", "2nd Owner"]})
    assert len(clean_data(raw)) == 1

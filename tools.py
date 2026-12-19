"""tools.py - our data and our helper functions.

load_data() reads the raw otomoto offers from data/used_cars_raw.csv,
cleans them and returns one clean table. app.py and keras_part.ipynb both use it,
so the website and the notebook always work on exactly the same data.
"""
import pandas as pd

RAW_FILE = "data/used_cars_raw.csv"
COLLECTION_YEAR = 2026          # we collected all offers on 19.12.2026 -> age = 2026 - year

# the columns our models use as inputs (the same list in app.py and in the notebook)
FEATURES = ["age", "mileage_km", "power_hp", "is_corolla", "is_hybrid", "is_automatic", "is_damaged"]
TARGET = "price_pln"


def text_to_number(column):
    """'45 900 zł' -> 45900.0, '148 000 km' -> 148000.0, '1 598 cm3' -> 1598.0, '110 KM' -> 110.0

    Keep only the digits: remove everything that is not 0-9 (spaces, zł, km, cm3, KM).
    The '3' of 'cm3' must go first, otherwise '1 598 cm3' would become 15983.
    An empty cell stays empty (NaN).
    """
    text = column.astype(str).str.replace("cm3", "", regex=False)     # 1. remove the unit cm3 (it has a digit in it!)
    text = text.str.replace(r"[^0-9]", "", regex=True)                 # 2. keep only digits
    return pd.to_numeric(text, errors="coerce")                         # 3. text -> number, "" -> NaN


def load_data():
    """Read the raw data, clean it, return one clean table (a DataFrame)."""
    # 1. read the raw file: every value is still text exactly as otomoto shows it
    data = pd.read_csv(RAW_FILE, dtype=str)

    # 2. duplicates: the same offer twice (same offer_id) -> keep only the first one
    data = data.drop_duplicates(subset="offer_id")

    # 3. text -> numbers
    data["price_pln"] = text_to_number(data["price"])          # "45 900 zł"  -> 45900
    data["mileage_km"] = text_to_number(data["mileage"])       # "148 000 km" -> 148000
    data["engine_cm3"] = text_to_number(data["engine"])        # "1 598 cm3"  -> 1598
    data["power_hp"] = text_to_number(data["power"])           # "110 KM"     -> 110 (empty -> NaN)
    data["year"] = pd.to_numeric(data["year"])

    # 4. the same engine is written in different ways: 1 296, 1 298, 1 299, 1 300 cm3 are all "1.3".
    #    We round to litres with one decimal, so cars with the same engine end up in one group.
    data["engine_l"] = (data["engine_cm3"] / 1000).round(1)               # 1598 -> 1.6

    # 5. missing power: one OLX offer has no KM. We fill it with the median power
    #    of cars with the SAME engine size in litres (a 1.3 engine has about the same power in every car)
    same_engine_median = data.groupby("engine_l")["power_hp"].transform("median")
    data["power_hp"] = data["power_hp"].fillna(same_engine_median)
    data["power_hp"] = data["power_hp"].fillna(data["power_hp"].median())   # if no other car has that engine

    # 6. remove impossible rows: no price, no mileage, or a price of 0
    data = data.dropna(subset=["price_pln", "mileage_km"])
    data = data[data["price_pln"] > 0]

    # 7. fuel: only 2 cars are "Benzyna+LPG" -> too few for their own group.
    #    An LPG car is a petrol car with a gas tank added, so we count it as petrol.
    data["fuel_group"] = data["fuel"].replace({"Benzyna+LPG": "Benzyna"})

    # 8. new columns
    data["age"] = COLLECTION_YEAR - data["year"]                          # how old the car is
    data["is_corolla"] = (data["model"] == "Corolla").astype(int)         # 1 = Corolla, 0 = Yaris
    data["is_hybrid"] = (data["fuel_group"] == "Hybryda").astype(int)     # 1 = hybrid
    data["is_automatic"] = (data["gearbox"] == "Automatyczna").astype(int)
    data["is_damaged"] = (data["damaged"] == "Tak").astype(int)           # empty = not damaged
    data["is_private"] = (data["seller"] == "Osoba prywatna").astype(int)

    # 9. keep only the columns we need, in a clear order
    columns = ["offer_id", "model", "year", "age", "price_pln", "mileage_km", "engine_cm3", "engine_l", "power_hp",
               "fuel", "fuel_group", "gearbox", "damaged", "city", "seller",
               "is_corolla", "is_hybrid", "is_automatic", "is_damaged", "is_private", "link", "collected_by"]
    return data[columns].reset_index(drop=True)

# 00_preprocess.py
import pandas as pd

df = pd.read_csv("data/Car_Price.xls")
print("Raw shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows (excluding ID):", df.drop(columns=["car_ID"]).duplicated().sum())

# 1. Drop the columns that are not needed for analysis
df = df.drop(columns=["car_ID"])

# 2. Extract and normalize the car company name
df["carCompany"] = df["CarName"].str.split().str[0].str.lower()
typo_map = {
    "maxda": "mazda",
    "porcshce": "porsche",
    "toyouta": "toyota",
    "vokswagen": "volkswagen",
    "vw": "volkswagen",
    "alfa-romero": "alfa-romeo",
}
df["carCompany"] = df["carCompany"].replace(typo_map)
df = df.drop(columns=["CarName"])

# 3. Convert actual counts from words to integers.
num_map = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "eight": 8,
    "twelve": 12,
}

for col in ["doornumber", "cylindernumber"]:
    encoded = df[col].str.strip().str.lower().map(num_map)
    if encoded.isna().any():
        unknown = df.loc[encoded.isna(), col].unique().tolist()
        raise ValueError(f"{col}: missing or unmapped values {unknown}")
    df[col] = encoded.astype("int64")

# 4. Inspect rare levels before deciding how to group them in the model.
# Cylinder counts can still be treated as factors in R if appropriate.
categorical_cols = [
    "symboling", "carCompany", "fueltype", "aspiration", "doornumber",
    "carbody", "drivewheel", "enginelocation", "enginetype",
    "cylindernumber", "fuelsystem",
]
print("Rare levels (<5 observations, descriptive only):")
for col in categorical_cols:
    counts = df[col].value_counts()
    rare = counts[counts < 5]
    if not rare.empty:
        print(f"  {col}: {rare.to_dict()}")

df.to_csv("data/data_clean.csv", index=False)
print("Done! Shape:", df.shape)

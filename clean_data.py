
import pandas as pd
import os

print("DATA CLEANING STARTED")

# --------------------------------------------------
# 1. CREATE CLEAN DIRECTORY
# --------------------------------------------------

os.makedirs("data/clean", exist_ok=True)

# --------------------------------------------------
# 2. LOAD RAW DATA
# --------------------------------------------------

subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

print("\nRaw data loaded successfully")

# --------------------------------------------------
# 3. CLEAN SUBSCRIBERS
# --------------------------------------------------

# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

# Standardize city names
city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Standardize auto-renew
renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map(renew_mapping)
)

# Convert invalid ages into missing values
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA

print("\nSUBSCRIBERS CLEANED")
print("Rows:", len(subscribers))
print("\nCity counts:")
print(subscribers["city"].value_counts())
print("\nMissing age:", subscribers["age"].isna().sum())
print("Missing payment mode:",
      subscribers["payment_mode"].isna().sum())

# --------------------------------------------------
# 4. CLEAN RECHARGES
# --------------------------------------------------

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Remove unknown subscriber IDs
valid_subscribers = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscribers)
].copy()

# Convert recharge amount into numeric values
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Build subscriber-to-monthly-price mapping
price_mapping = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Count invalid amounts before rebuilding
invalid_count = recharges["amount_inr"].isna().sum()

# Rebuild invalid amounts using monthly recharge
recharges["amount_inr"] = recharges["amount_inr"].fillna(
    recharges["subscriber_id"].map(price_mapping)
)

# Verify all amounts were rebuilt
if recharges["amount_inr"].isna().any():
    raise ValueError("Some recharge amounts could not be rebuilt")

# Convert amount to integer
recharges["amount_inr"] = recharges["amount_inr"].astype(int)

# Standardize status
recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

# Convert recharge date into datetime
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="raise"
)

print("\nRECHARGES CLEANED")
print("Rows:", len(recharges))
print("Amounts rebuilt:", invalid_count)
print("\nStatus counts:")
print(recharges["status"].value_counts())

successful_total = recharges.loc[
    recharges["status"] == "success",
    "amount_inr"
].sum()

print("\nSuccessful recharge total:", successful_total)

# --------------------------------------------------
# 5. SAVE CLEAN FILES
# --------------------------------------------------

subscribers.to_csv(
    "data/clean/subscribers.csv", index=False
)

recharges.to_csv(
    "data/clean/recharges.csv", index=False
)

# Plans must be copied unchanged
plans.to_csv(
    "data/clean/plans.csv", index=False
)

print("\nCLEAN FILES SAVED SUCCESSFULLY")
print("DATA CLEANING COMPLETED")

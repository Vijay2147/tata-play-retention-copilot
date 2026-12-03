
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "clean" / "modeling_table.csv"

df = pd.read_csv(INPUT_FILE)

X = df.drop(columns=["churned"])
y = df["churned"]

# First: reserve 20% for final testing
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second: split remaining 80% into 60% training and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)

# Save each split for reproducibility
for name, X_part, y_part in [
    ("train", X_train, y_train),
    ("validation", X_val, y_val),
    ("test", X_test, y_test)
]:
    output = X_part.copy()
    output["churned"] = y_part
    output.to_csv(
        BASE_DIR / "data" / "clean" / f"{name}_data.csv",
        index=False
    )

print("DATA SPLIT SUMMARY")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

for name, target in [
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:
    print(f"\n{name}:")
    print(target.value_counts().sort_index())
    print("Churn percentage:", round(target.mean() * 100, 2), "%")

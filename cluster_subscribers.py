
import os
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# 2. Select exactly the three required features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# 3. Check missing values
print("Missing values:")
print(X.isnull().sum())

if X.isnull().sum().any():
    raise ValueError(
        "Missing values found. Check the clean subscriber data before clustering."
    )

# 4. Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Test K values from 2 to 8
results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "inertia": round(inertia, 2),
        "silhouette": round(silhouette, 3)
    })

# 6. Display comparison table
results_df = pd.DataFrame(results)

print("\nK-MEANS CLUSTER COMPARISON")
print(results_df.to_string(index=False))

# 7. Save results
os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/kmeans_comparison.csv",
    index=False
)

print("\nResults saved to outputs/kmeans_comparison.csv")
print("\nK-MEANS ANALYSIS COMPLETED")

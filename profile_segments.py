
import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

# 1. Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# 2. Select clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# 3. Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Fit K-means with K=4
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

# 5. Profile each segment
profile = df.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] = profile["churn_rate"] * 100

print("\nSEGMENT PROFILE")
print(profile.round(2).to_string(index=False))

# 6. Assign business names based on segment profiles
segment_names = {
    0: "Low-Spend Established",
    1: "Mid-Spend Loyal",
    2: "Premium",
    3: "At-Risk"
}

profile["segment_name"] = profile["segment_id"].map(segment_names)

# 7. Create segment name mapping
segment_mapping = dict(
    zip(profile["segment_id"], profile["segment_name"])
)

df["segment_name"] = df["segment_id"].map(segment_mapping)

print("\nNAMED SEGMENTS")
print(
    profile[
        [
            "segment_id",
            "segment_name",
            "subscriber_count",
            "mean_tenure",
            "mean_weekly_hours",
            "mean_monthly_recharge",
            "churn_rate"
        ]
    ].round(2).to_string(index=False)
)

# 8. Save segment assignments
os.makedirs("outputs", exist_ok=True)

df[["subscriber_id", "segment_id", "segment_name"]].to_csv(
    "outputs/segments.csv",
    index=False
)

profile.to_csv(
    "outputs/segment_profiles.csv",
    index=False
)

# 9. Assign a new subscriber manually
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[features])

# Calculate Euclidean distance to every centroid
distances = pairwise_distances(
    new_scaled,
    kmeans.cluster_centers_,
    metric="euclidean"
)[0]

nearest_segment_id = int(np.argmin(distances))

# Confirm with KMeans predict
predicted_segment_id = int(kmeans.predict(new_scaled)[0])

print("\nNEW SUBSCRIBER ASSIGNMENT")
print("Distances:", np.round(distances, 2))
print("Nearest segment ID:", nearest_segment_id)
print("Nearest segment name:", segment_mapping[nearest_segment_id])
print("KMeans prediction:", predicted_segment_id)
print("Distance to nearest centroid:", round(distances[nearest_segment_id], 2))

assert nearest_segment_id == predicted_segment_id, (
    "Manual nearest-centroid assignment does not match KMeans prediction"
)

print("\nSEGMENT FILES SAVED")
print("outputs/segments.csv")
print("outputs/segment_profiles.csv")
print("\nTASK 2 COMPLETED")

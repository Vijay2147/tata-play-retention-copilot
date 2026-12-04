
import pandas as pd

# 1. Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# 2. Select the five required features
features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "monthly_recharge_inr"
]

X = df[features]

# 3. Calculate correlation matrix
correlation_matrix = X.corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

# 4. Extract unique feature pairs
print("\nFEATURE PAIRS WITH ABSOLUTE CORRELATION")

for i in range(len(features)):
    for j in range(i + 1, len(features)):

        feature_1 = features[i]
        feature_2 = features[j]

        correlation = correlation_matrix.loc[
            feature_1, feature_2
        ]

        print(
            f"{feature_1} vs {feature_2}: "
            f"{correlation:.3f} "
            f"(absolute: {abs(correlation):.3f})"
        )

# 5. Save correlation matrix
correlation_matrix.to_csv(
    "outputs/correlation_matrix.csv"
)

print("\nCorrelation matrix saved to outputs/correlation_matrix.csv")
print("\nCORRELATION ANALYSIS COMPLETED")

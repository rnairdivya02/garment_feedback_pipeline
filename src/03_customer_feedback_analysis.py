
import os
import pandas as pd

# Load original dataset
RAW_PATH = os.path.join("data", "raw_reviews.csv")

df = pd.read_csv(RAW_PATH)

# Create rating-based indicators
df["is_positive"] = df["Rating"].isin([4, 5])
df["is_negative"] = df["Rating"].isin([1, 2])

# Overall customer feedback KPIs
print("\n========== OVERALL CUSTOMER FEEDBACK KPIs ==========")

total_reviews = len(df)

print("Total reviews:", total_reviews)
print("Average rating:", round(df["Rating"].mean(), 2))

print(
    "Positive review rate:",
    round(df["is_positive"].mean() * 100, 2), "%"
)

print(
    "Negative review rate:",
    round(df["is_negative"].mean() * 100, 2), "%"
)

print(
    "Recommendation rate:",
    round(df["Recommended IND"].mean() * 100, 2), "%"
)

print(
    "Average helpful votes:",
    round(df["Positive Feedback Count"].mean(), 2)
)

# Department-wise analysis
department_summary = (
    df.groupby("Department Name", dropna=False)
    .agg(
        total_reviews=("Rating", "size"),
        average_rating=("Rating", "mean"),
        median_rating=("Rating", "median"),
        positive_reviews=("is_positive", "sum"),
        negative_reviews=("is_negative", "sum"),
        recommendation_count=("Recommended IND", "sum"),
        average_helpful_votes=("Positive Feedback Count", "mean")
    )
    .reset_index()
)

# Calculate department-level rates
department_summary["positive_rate_pct"] = (
    department_summary["positive_reviews"]
    / department_summary["total_reviews"] * 100
)

department_summary["negative_rate_pct"] = (
    department_summary["negative_reviews"]
    / department_summary["total_reviews"] * 100
)

department_summary["recommendation_rate_pct"] = (
    department_summary["recommendation_count"]
    / department_summary["total_reviews"] * 100
)

# Round numerical results
numeric_columns = [
    "average_rating",
    "average_helpful_votes",
    "positive_rate_pct",
    "negative_rate_pct",
    "recommendation_rate_pct"
]

department_summary[numeric_columns] = (
    department_summary[numeric_columns].round(2)
)

# Sort by review volume
department_summary = department_summary.sort_values(
    "total_reviews",
    ascending=False
)

print("\n========== DEPARTMENT-WISE CUSTOMER FEEDBACK ==========")
print(department_summary.to_string(index=False))

# Rating and recommendation relationship
print("\n========== RATING VS RECOMMENDATION ==========")

rating_recommendation = pd.crosstab(
    df["Rating"],
    df["Recommended IND"],
    normalize="index"
) * 100

print(rating_recommendation.round(2))

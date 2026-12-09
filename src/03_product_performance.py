import os
import pandas as pd

# Load original dataset
RAW_PATH = os.path.join("data", "raw_reviews.csv")

df = pd.read_csv(RAW_PATH)

# Product review count distribution
product_review_counts = (
    df.groupby("Clothing ID")
    .size()
)

print("\n========== PRODUCT REVIEW COUNT DISTRIBUTION ==========")

print(
    product_review_counts.describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95]
    )
)

print("\nProducts with at least:")

for threshold in [5, 10, 20, 30, 50, 100]:
    count = (product_review_counts >= threshold).sum()

    print(f"{threshold} reviews: {count} products")

    # Minimum review threshold coverage analysis

total_products = len(product_review_counts)
total_reviews = len(df)

print("\n========== THRESHOLD COVERAGE ANALYSIS ==========")

for threshold in [5, 10, 20, 30, 50, 100]:

    eligible_products = product_review_counts[
        product_review_counts >= threshold
    ]

    products_retained = len(eligible_products)
    reviews_retained = eligible_products.sum()

    product_coverage = (
        products_retained / total_products
    ) * 100

    review_coverage = (
        reviews_retained / total_reviews
    ) * 100

    print(f"\nMinimum {threshold} reviews:")
    print(f"Products retained: {products_retained}")
    print(f"Product coverage: {product_coverage:.2f}%")
    print(f"Reviews retained: {reviews_retained}")
    print(f"Review coverage: {review_coverage:.2f}%")

    # Product-level customer feedback analysis

product_summary = (
    df.groupby("Clothing ID")
    .agg(
        total_reviews=("Rating", "size"),
        average_rating=("Rating", "mean"),
        median_rating=("Rating", "median"),
        positive_reviews=(
            "Rating", lambda x: (x >= 4).sum()
        ),
        negative_reviews=(
            "Rating", lambda x: (x <= 2).sum()
        ),
        recommendation_count=("Recommended IND", "sum"),
        average_helpful_votes=("Positive Feedback Count", "mean")
    )
    .reset_index()
)

# Calculate percentage-based KPIs

product_summary["positive_rate_pct"] = (
    product_summary["positive_reviews"]
    / product_summary["total_reviews"]
) * 100

product_summary["negative_rate_pct"] = (
    product_summary["negative_reviews"]
    / product_summary["total_reviews"]
) * 100

product_summary["recommendation_rate_pct"] = (
    product_summary["recommendation_count"]
    / product_summary["total_reviews"]
) * 100

# Apply minimum review threshold

MIN_REVIEWS = 30

eligible_product_summary = product_summary[
    product_summary["total_reviews"] >= MIN_REVIEWS
].copy()

# Display initial results

print("\n========== PRODUCT-LEVEL PERFORMANCE ==========")

print("Total products:", len(product_summary))
print("Eligible products:", len(eligible_product_summary))
print(
    "Reviews represented:",
    eligible_product_summary["total_reviews"].sum()
)

print("\nTop 10 products by review volume:")

print(
    eligible_product_summary
    .sort_values("total_reviews", ascending=False)
    .head(10)
    .round(2)
    .to_string(index=False)
)

# Identify products with concerning customer feedback

performance_columns = [
    "Clothing ID",
    "total_reviews",
    "average_rating",
    "negative_reviews",
    "negative_rate_pct",
    "recommendation_rate_pct"
]

# Ranking by proportion of negative feedback

print("\n========== TOP 10 PRODUCTS BY NEGATIVE REVIEW RATE ==========")

print(
    eligible_product_summary
    .sort_values(
        ["negative_rate_pct", "negative_reviews"],
        ascending=[False, False]
    )
    [performance_columns]
    .head(10)
    .round(2)
    .to_string(index=False)
)

# Ranking by volume of negative feedback

print("\n========== TOP 10 PRODUCTS BY NEGATIVE REVIEW COUNT ==========")

print(
    eligible_product_summary
    .sort_values(
        ["negative_reviews", "negative_rate_pct"],
        ascending=[False, False]
    )
    [performance_columns]
    .head(10)
    .round(2)
    .to_string(index=False)
)

# Identify strong-performing products

positive_performance_columns = [
    "Clothing ID",
    "total_reviews",
    "average_rating",
    "positive_reviews",
    "positive_rate_pct",
    "negative_rate_pct",
    "recommendation_rate_pct"
]

# Ranking by positive review rate

print("\n========== TOP 10 PRODUCTS BY POSITIVE REVIEW RATE ==========")

print(
    eligible_product_summary
    .sort_values(
        ["positive_rate_pct", "total_reviews"],
        ascending=[False, False]
    )
    [positive_performance_columns]
    .head(10)
    .round(2)
    .to_string(index=False)
)

# Ranking by recommendation rate

print("\n========== TOP 10 PRODUCTS BY RECOMMENDATION RATE ==========")

print(
    eligible_product_summary
    .sort_values(
        ["recommendation_rate_pct", "total_reviews"],
        ascending=[False, False]
    )
    [positive_performance_columns]
    .head(10)
    .round(2)
    .to_string(index=False)
)

# Export product-level performance data
PROCESSED_DIR = os.path.join("data", "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)

PRODUCT_SUMMARY_PATH = os.path.join(
    PROCESSED_DIR,
    "product_summary.csv"
)

product_summary.to_csv(
    PRODUCT_SUMMARY_PATH,
    index=False
)

print("\n========== PRODUCT SUMMARY EXPORTED ==========")
print("File saved to:", PRODUCT_SUMMARY_PATH)
print("Rows exported:", len(product_summary))
print("Columns exported:", len(product_summary.columns))
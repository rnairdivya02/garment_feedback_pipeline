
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

# Check product category consistency

category_columns = [
    "Division Name",
    "Department Name",
    "Class Name"
]

product_category_check = (
    df.groupby("Clothing ID")[category_columns]
    .nunique()
    .reset_index()
)

print("\n========== PRODUCT CATEGORY CONSISTENCY ==========")

for column in category_columns:

    inconsistent_products = product_category_check[
        product_category_check[column] > 1
    ]

    print(
        f"Products with multiple {column}: "
        f"{len(inconsistent_products)}"
    )

# Identify products with inconsistent categories

category_conflicts = product_category_check[
    (product_category_check[category_columns] > 1)
    .any(axis=1)
]

print("\nTotal products with category conflicts:")
print(len(category_conflicts))

print("\nProducts with category conflicts:")
print(category_conflicts.to_string(index=False))

# Investigate conflicting category values

conflict_details = (
    df[df["Clothing ID"].isin(
        category_conflicts["Clothing ID"]
    )]
    .groupby(
        ["Clothing ID"] + category_columns,
        dropna=False
    )
    .size()
    .reset_index(name="review_count")
)

print("\n========== DIVISION CONFLICT PATTERNS ==========")

division_patterns = (
    df.groupby("Clothing ID")["Division Name"]
    .agg(lambda x: tuple(sorted(x.dropna().unique())))
)

division_patterns = division_patterns[
    division_patterns.map(len) > 1
]

print(division_patterns.value_counts())

print("\n========== SAMPLE CATEGORY CONFLICTS ==========")

sample_ids = [986, 1078, 834, 1119]

print(
    conflict_details[
        conflict_details["Clothing ID"].isin(sample_ids)
    ]
    .to_string(index=False)
)

print("\n========== MISSING PRODUCT CATEGORY MAPPINGS ==========")

for column in category_columns:
    print(
        f"Products with no known {column}: "
        f"{(product_category_check[column] == 0).sum()}"
    )

    # Build product-level category mapping

def resolve_category(values):

    unique_values = sorted(values.dropna().unique())

    if len(unique_values) == 0:
        return "Unknown"

    elif len(unique_values) == 1:
        return unique_values[0]

    else:
        return "Multiple"


product_category_mapping = (
    df.groupby("Clothing ID")[category_columns]
    .agg(resolve_category)
    .reset_index()
)

# Preserve original category values

def combine_categories(values):

    unique_values = sorted(values.dropna().unique())

    if len(unique_values) == 0:
        return "Unknown"

    return " | ".join(unique_values)


for column in category_columns:

    category_values = (
        df.groupby("Clothing ID")[column]
        .agg(combine_categories)
    )

    product_category_mapping[f"{column} Values"] = (
        product_category_mapping["Clothing ID"]
        .map(category_values)
    )

    # Validate product category mapping

print("\n========== PRODUCT CATEGORY MAPPING VALIDATION ==========")

print(
    "Total mapped products:",
    len(product_category_mapping)
)

print(
    "Unique Clothing IDs:",
    product_category_mapping["Clothing ID"].nunique()
)

print(
    "Duplicate Clothing IDs:",
    product_category_mapping["Clothing ID"].duplicated().sum()
)

print("\nCategory mapping distributions:")

for column in category_columns:

    print(f"\n{column}:")
    print(product_category_mapping[column].value_counts())


print("\n========== SAMPLE PRODUCT CATEGORY MAPPING ==========")

print(
    product_category_mapping[
        product_category_mapping["Clothing ID"].isin(
            [834, 986, 1078, 1119, 492]
        )
    ]
    .to_string(index=False)
)
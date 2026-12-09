import os
import pandas as pd

# Define processed data paths
PROCESSED_DIR = os.path.join("data", "processed")

PRODUCT_SUMMARY_PATH = os.path.join(
    PROCESSED_DIR,
    "product_summary.csv"
)

CATEGORY_MAPPING_PATH = os.path.join(
    PROCESSED_DIR,
    "product_category_mapping.csv"
)

# Load processed datasets
product_summary = pd.read_csv(PRODUCT_SUMMARY_PATH)

product_category_mapping = pd.read_csv(
    CATEGORY_MAPPING_PATH
)

print("Product summary shape:", product_summary.shape)
print("Category mapping shape:", product_category_mapping.shape)

# Merge product performance with category information
product_performance = product_summary.merge(
    product_category_mapping,
    on="Clothing ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\n========== MERGE VALIDATION ==========")

print("Products before merge:", len(product_summary))
print("Products after merge:", len(product_performance))

print(
    "Unique Clothing IDs:",
    product_performance["Clothing ID"].nunique()
)

print(
    "Duplicate Clothing IDs:",
    product_performance["Clothing ID"].duplicated().sum()
)

print("\nMerge status:")
print(product_performance["_merge"].value_counts())

print("\n========== METRIC INTEGRITY ==========")

print(
    "Total reviews before merge:",
    product_summary["total_reviews"].sum()
)

print(
    "Total reviews after merge:",
    product_performance["total_reviews"].sum()
)

print(
    "Negative reviews before merge:",
    product_summary["negative_reviews"].sum()
)

print(
    "Negative reviews after merge:",
    product_performance["negative_reviews"].sum()
)

# Remove temporary merge validation column
product_performance = product_performance.drop(
    columns=["_merge"]
)

# Define minimum review threshold
MIN_REVIEWS = 30

# Identify products eligible for comparative analysis
product_performance["is_eligible"] = (
    product_performance["total_reviews"] >= MIN_REVIEWS
)

print("\n========== PRODUCT ELIGIBILITY ==========")

print("Total products:", len(product_performance))

print(
    "Eligible products:",
    product_performance["is_eligible"].sum()
)

print(
    "Ineligible products:",
    (~product_performance["is_eligible"]).sum()
)

# Calculate department-level threshold coverage
department_coverage = (
    product_performance
    .groupby("Department Name")
    .agg(
        total_products=("Clothing ID", "size"),
        eligible_products=("is_eligible", "sum"),
        total_reviews=("total_reviews", "sum")
    )
    .reset_index()
)

# Calculate reviews represented by eligible products
eligible_department_reviews = (
    product_performance[
        product_performance["is_eligible"]
    ]
    .groupby("Department Name")["total_reviews"]
    .sum()
)

department_coverage["eligible_reviews"] = (
    department_coverage["Department Name"]
    .map(eligible_department_reviews)
    .fillna(0)
    .astype(int)
)

# Calculate coverage percentages
department_coverage["product_coverage_pct"] = (
    department_coverage["eligible_products"]
    / department_coverage["total_products"]
    * 100
)

department_coverage["review_coverage_pct"] = (
    department_coverage["eligible_reviews"]
    / department_coverage["total_reviews"]
    * 100
)

department_coverage = department_coverage.sort_values(
    "total_reviews",
    ascending=False
)

print("\n========== DEPARTMENT THRESHOLD COVERAGE ==========")

print(
    department_coverage.round(2).to_string(index=False)
)

# Calculate overall negative review benchmark
overall_negative_rate = (
    product_performance["negative_reviews"].sum()
    / product_performance["total_reviews"].sum()
    * 100
)

print("\n========== NEGATIVE REVIEW BENCHMARK ==========")

print(
    f"Overall negative review rate: "
    f"{overall_negative_rate:.2f}%"
)

# Create eligible product dataset
eligible_products = product_performance[
    product_performance["is_eligible"]
].copy()

# Calculate deviation from overall benchmark
eligible_products["negative_rate_gap_pp"] = (
    eligible_products["negative_rate_pct"]
    - overall_negative_rate
)

# Identify products above the benchmark
above_benchmark = eligible_products[
    eligible_products["negative_rate_gap_pp"] > 0
]

print("Eligible products:", len(eligible_products))

print(
    "Products above negative review benchmark:",
    len(above_benchmark)
)

print(
    "Products at or below negative review benchmark:",
    len(eligible_products) - len(above_benchmark)
)

# Explore negative review volume among eligible products
print("\n========== NEGATIVE REVIEW COUNT DISTRIBUTION ==========")

print(
    eligible_products["negative_reviews"]
    .describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95]
    )
    .round(2)
)

print("\n========== NEGATIVE REVIEW VOLUME THRESHOLDS ==========")

for percentile in [0.50, 0.75, 0.90, 0.95]:

    threshold = eligible_products[
        "negative_reviews"
    ].quantile(percentile)

    products_retained = (
        eligible_products["negative_reviews"] >= threshold
    ).sum()

    print(
        f"Percentile: {percentile * 100:.0f}% | "
        f"Threshold: {threshold:.2f} | "
        f"Products retained: {products_retained}"
    )

    # Define negative review volume threshold
negative_volume_threshold = (
    eligible_products["negative_reviews"].quantile(0.75)
)

# Calculate benchmark deviation for all products
product_performance["negative_rate_gap_pp"] = (
    product_performance["negative_rate_pct"]
    - overall_negative_rate
)


# Classify products based on customer feedback
def classify_product_priority(row):

    if not row["is_eligible"]:
        return "Insufficient Evidence"

    high_rate = (
        row["negative_rate_pct"] > overall_negative_rate
    )

    high_volume = (
        row["negative_reviews"] >= negative_volume_threshold
    )

    if high_rate and high_volume:
        return "High Priority"

    elif high_rate:
        return "Rate Concern"

    elif high_volume:
        return "Volume Concern"

    else:
        return "Routine Monitoring"


# Apply classification to all products
product_performance["priority_category"] = (
    product_performance.apply(
        classify_product_priority,
        axis=1
    )
)

print("\n========== PRODUCT PRIORITY CLASSIFICATION ==========")

print(
    "Negative review rate benchmark:",
    round(overall_negative_rate, 2)
)

print(
    "Negative review volume threshold:",
    negative_volume_threshold
)

print("\nProducts by priority category:")

print(
    product_performance["priority_category"].value_counts()
)

print(
    "\nTotal classified products:",
    product_performance["priority_category"].count()
)

# Extract high-priority products
high_priority_products = product_performance[
    product_performance["priority_category"] == "High Priority"
].copy()

# Sort by negative feedback volume and rate
high_priority_products = high_priority_products.sort_values(
    ["negative_reviews", "negative_rate_pct"],
    ascending=[False, False]
)

# Select relevant investigation metrics
investigation_columns = [
    "Clothing ID",
    "Department Name",
    "Class Name",
    "total_reviews",
    "average_rating",
    "negative_reviews",
    "negative_rate_pct",
    "negative_rate_gap_pp",
    "recommendation_rate_pct"
]

print("\n========== HIGH PRIORITY PRODUCTS ==========")

print(
    high_priority_products[investigation_columns]
    .round(2)
    .to_string(index=False)
)

# Measure negative feedback concentration
high_priority_negative_reviews = (
    high_priority_products["negative_reviews"].sum()
)

total_negative_reviews = (
    product_performance["negative_reviews"].sum()
)

eligible_negative_reviews = (
    eligible_products["negative_reviews"].sum()
)

print("\n========== HIGH PRIORITY FEEDBACK CONCENTRATION ==========")

print("High priority products:", len(high_priority_products))

print(
    "Total reviews represented:",
    high_priority_products["total_reviews"].sum()
)

print(
    "Negative reviews represented:",
    high_priority_negative_reviews
)

print(
    "Share of all negative reviews:",
    round(
        high_priority_negative_reviews
        / total_negative_reviews * 100,
        2
    ),
    "%"
)

print(
    "Share of eligible negative reviews:",
    round(
        high_priority_negative_reviews
        / eligible_negative_reviews * 100,
        2
    ),
    "%"
)

# Calculate department-level priority distribution
department_priority = pd.crosstab(
    product_performance["Department Name"],
    product_performance["priority_category"]
)

# Arrange priority categories in a meaningful order
priority_order = [
    "High Priority",
    "Rate Concern",
    "Volume Concern",
    "Routine Monitoring",
    "Insufficient Evidence"
]

department_priority = department_priority.reindex(
    columns=priority_order,
    fill_value=0
)

# Calculate total and eligible products
department_priority["total_products"] = (
    department_priority[priority_order].sum(axis=1)
)

department_priority["eligible_products"] = (
    department_priority["total_products"]
    - department_priority["Insufficient Evidence"]
)

# Calculate high-priority rate among eligible products
department_priority["high_priority_pct"] = (
    department_priority["High Priority"]
    / department_priority["eligible_products"].replace(0, float("nan"))
    * 100
)

print("\n========== DEPARTMENT PRIORITY DISTRIBUTION ==========")

print(
    department_priority.round(2).to_string()
)

print("\n========== DEPARTMENT PRIORITY VALIDATION ==========")

print(
    "Total products:",
    department_priority["total_products"].sum()
)

print(
    "Eligible products:",
    department_priority["eligible_products"].sum()
)

print(
    "High priority products:",
    department_priority["High Priority"].sum()
)

print(
    "Insufficient evidence products:",
    department_priority["Insufficient Evidence"].sum()
)

# Define final analytical output paths
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

PRODUCT_PERFORMANCE_PATH = os.path.join(
    PROCESSED_DIR,
    "product_performance.csv"
)

HIGH_PRIORITY_PATH = os.path.join(
    OUTPUT_DIR,
    "high_priority_products.csv"
)

DEPARTMENT_COVERAGE_PATH = os.path.join(
    OUTPUT_DIR,
    "department_threshold_coverage.csv"
)

DEPARTMENT_PRIORITY_PATH = os.path.join(
    OUTPUT_DIR,
    "department_priority_summary.csv"
)

# Export complete product performance dataset
product_performance.to_csv(
    PRODUCT_PERFORMANCE_PATH,
    index=False
)

# Export actionable high-priority investigation list
high_priority_products[investigation_columns].to_csv(
    HIGH_PRIORITY_PATH,
    index=False
)

# Export department threshold coverage
department_coverage.to_csv(
    DEPARTMENT_COVERAGE_PATH,
    index=False
)

# Export department priority distribution
department_priority.reset_index().to_csv(
    DEPARTMENT_PRIORITY_PATH,
    index=False
)

print("\n========== FINAL ANALYTICAL EXPORTS ==========")

print(
    "Product performance:",
    PRODUCT_PERFORMANCE_PATH,
    "| Rows:", len(product_performance)
)

print(
    "High priority products:",
    HIGH_PRIORITY_PATH,
    "| Rows:", len(high_priority_products)
)

print(
    "Department threshold coverage:",
    DEPARTMENT_COVERAGE_PATH,
    "| Rows:", len(department_coverage)
)

print(
    "Department priority summary:",
    DEPARTMENT_PRIORITY_PATH,
    "| Rows:", len(department_priority)
)
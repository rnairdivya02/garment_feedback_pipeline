import os
import pandas as pd

# Load original dataset
RAW_PATH = os.path.join("data", "raw_reviews.csv")

df = pd.read_csv(RAW_PATH)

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

# Export validated product category mapping
PROCESSED_DIR = os.path.join("data", "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)

CATEGORY_MAPPING_PATH = os.path.join(
    PROCESSED_DIR,
    "product_category_mapping.csv"
)

product_category_mapping.to_csv(
    CATEGORY_MAPPING_PATH,
    index=False
)

print("\n========== PRODUCT CATEGORY MAPPING EXPORTED ==========")
print("File saved to:", CATEGORY_MAPPING_PATH)
print("Rows exported:", len(product_category_mapping))
print("Columns exported:", len(product_category_mapping.columns))
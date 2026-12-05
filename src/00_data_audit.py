
import os
import pandas as pd

RAW_PATH = os.path.join("data", "raw_reviews.csv")


def audit_dataset():
    print("Loading original dataset...")
    df = pd.read_csv(RAW_PATH)

    # Investigate inconsistent garment metadata
    metadata_columns = [
        "Division Name",
        "Department Name",
        "Class Name"
    ]

    metadata_counts = (
        df.groupby("Clothing ID")[metadata_columns]
        .nunique()
    )

    inconsistent_ids = metadata_counts[
        (metadata_counts > 1).any(axis=1)
    ].index

    print("\n========== INCONSISTENT METADATA DETAILS ==========")

    for clothing_id in inconsistent_ids[:5]:
        print(f"\nClothing ID: {clothing_id}")
        print(
            df.loc[
                df["Clothing ID"] == clothing_id,
                metadata_columns
            ].drop_duplicates().to_string(index=False)
        )

    print("\n========== INCONSISTENCY BY COLUMN ==========")

    for column in metadata_columns:
        count = (metadata_counts[column] > 1).sum()
        print(f"{column}: {count} inconsistent clothing IDs")

    print("\n========== CLASS NAME INCONSISTENCY ==========")

    class_inconsistent_ids = metadata_counts[
        metadata_counts["Class Name"] > 1
    ].index

    for clothing_id in class_inconsistent_ids:
        print(f"\nClothing ID: {clothing_id}")

        print(
            df.loc[
                df["Clothing ID"] == clothing_id,
                ["Division Name", "Department Name", "Class Name"]
            ].drop_duplicates().to_string(index=False)
        )
        
    print("\n========== BASIC INFORMATION ==========")
    print("Number of rows:", len(df))
    print("Number of columns:", len(df.columns))
    print("\nColumn names:")
    print(df.columns.tolist())

    print("\n========== MISSING VALUES ==========")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing if not missing.empty else "No missing values found.")

    print("\n========== DUPLICATES ==========")
    print("Exact duplicate rows:", df.duplicated().sum())

    print("\n========== RATING DISTRIBUTION ==========")
    if "Rating" in df.columns:
        print(df["Rating"].value_counts().sort_index())

    print("\n========== GARMENT INFORMATION ==========")
    if "Clothing ID" in df.columns:
        print("Unique clothing IDs:", df["Clothing ID"].nunique())

        metadata_columns = [
            "Division Name",
            "Department Name",
            "Class Name"
        ]

        if all(col in df.columns for col in metadata_columns):
            consistency = (
                df.groupby("Clothing ID")[metadata_columns]
                .nunique(dropna=False)
            )

            inconsistent = consistency[
                (consistency > 1).any(axis=1)
            ]

            print(
                "Clothing IDs with inconsistent metadata:",
                len(inconsistent)
            )

            if not inconsistent.empty:
                print("\nExamples:")
                print(inconsistent.head(10))
    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    audit_dataset()

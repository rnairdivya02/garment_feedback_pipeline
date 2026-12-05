import os
import numpy as np
import pandas as pd

# Set seed for reproducible operational simulation
np.random.seed(42)

RAW_PATH = os.path.join("data", "raw_reviews.csv")
OUT_DIR = os.path.join("data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)


def build_relational_tables():
    print("Loading raw reviews dataset...")
    df = pd.read_csv(RAW_PATH)

    # Clean column names and keep useful fields
    df = df.rename(
        columns={
            "Clothing ID": "clothing_id",
            "Age": "age",
            "Title": "review_title",
            "Review Text": "review_text",
            "Rating": "rating",
            "Recommended IND": "recommended",
            "Positive Feedback Count": "helpful_votes",
            "Division Name": "division",
            "Department Name": "department",
            "Class Name": "garment_class",
        }
    )

    # Drop rows with missing garment metadata
    df = df.dropna(subset=["clothing_id"]).copy()
    df["clothing_id"] = df["clothing_id"].astype(int)

    # Identify garment metadata inconsistencies
    metadata_columns = ["division", "department", "garment_class"]

    metadata_counts = (
        df.groupby("clothing_id")[metadata_columns]
        .nunique(dropna=False)
    )

    inconsistent_garments = metadata_counts[
        (metadata_counts > 1).any(axis=1)
    ].copy()

    inconsistent_garments.to_csv(
        os.path.join(OUT_DIR, "garment_metadata_audit.csv")
    )

    print(
        f"Garment metadata conflicts identified: "
        f"{len(inconsistent_garments)}"
    )

    # 1. GARMENTS TABLE (Unique SKUs)

    metadata_columns = ["division", "department", "garment_class"]

    def resolve_metadata(series):
        values = series.dropna().astype(str).unique()

        if len(values) == 0:
            return "Unknown"
        elif len(values) > 1:
            return "Conflicting"
        else:
            return values[0]


    garments = (
        df.groupby("clothing_id")[metadata_columns]
        .agg(resolve_metadata)
        .reset_index()
    )

    garments["garment_id"] = garments["clothing_id"].apply(
        lambda x: f"GAR-{x:04d}"
    )

    garments["sample_size"] = np.random.choice(
        ["XS", "S", "M", "L", "XL"],
        size=len(garments),
        p=[0.1, 0.25, 0.35, 0.2, 0.1]
    )

    garments["sample_status"] = np.random.choice(
        ["Available", "Assigned", "Returned", "Damaged"],
        size=len(garments),
        p=[0.45, 0.30, 0.20, 0.05]
    )

    garments = garments[
        ["garment_id", "clothing_id", "division", "department",
        "garment_class", "sample_size", "sample_status"]
    ]

    # 2. REVIEWERS TABLE (Simulate 600 recurring panel reviewers)
    num_reviewers = 600
    reviewers = pd.DataFrame(
        {
            "reviewer_id": [f"REV-{i:04d}" for i in range(1, num_reviewers + 1)],
            "region": np.random.choice(
                ["Delhi NCR", "Mumbai", "Bengaluru", "Hyderabad", "Pune"],
                size=num_reviewers,
                p=[0.35, 0.20, 0.20, 0.15, 0.10],
            ),
            "reliability_tier": np.random.choice(
                ["Gold", "Standard", "Probation"],
                size=num_reviewers,
                p=[0.30, 0.55, 0.15],
            ),
        }
    )

    # 3. ASSIGNMENTS & FEEDBACK LOG TABLE
    n = len(df)
    assignments = pd.DataFrame(
        {
            "assignment_id": [f"ASN-{i:05d}" for i in range(1, n + 1)],
            "garment_id": df["clothing_id"].apply(lambda x: f"GAR-{x:04d}").values,
            "reviewer_id": np.random.choice(reviewers["reviewer_id"], size=n),
            "reviewer_age": df["age"].values,
            "rating": df["rating"].values,
            "recommended": df["recommended"].values,
            "helpful_votes": df["helpful_votes"].values,
            "review_title": df["review_title"].values,
            "review_text": df["review_text"].values,
        }
    )

    # Simulate realistic assignment, due, and submission dates
    base_dates = pd.to_datetime("2026-08-01") + pd.to_timedelta(
        np.random.randint(0, 90, size=n), unit="D"
    )
    assignments["assigned_date"] = base_dates
    assignments["due_date"] = assignments["assigned_date"] + pd.Timedelta(days=7)

    # Turnaround offset: mostly 2-10 days, plus ~5% unsubmitted (NaT)
    turnaround_days = np.random.normal(loc=5.5, scale=2.5, size=n).round().astype(int)
    turnaround_days = np.clip(turnaround_days, 1, 20)
    submitted_dates = assignments["assigned_date"] + pd.to_timedelta(turnaround_days, unit="D")
    missing_mask = np.random.rand(n) < 0.05
    submitted_dates = submitted_dates.mask(missing_mask, pd.NaT)
    assignments["submitted_date"] = submitted_dates

    # Simulate multimedia submission types & technical quality metadata
    media_types = np.random.choice(
        ["Text", "Image", "Video", "Audio"], size=n, p=[0.45, 0.25, 0.20, 0.10]
    )
    assignments["media_type"] = media_types

    # Duration (seconds) for Video/Audio; NaN for Text/Image
    durations = np.where(
        np.isin(media_types, ["Video", "Audio"]),
        np.random.gamma(shape=3.0, scale=8.0, size=n).round(1),
        np.nan,
    )
    assignments["media_duration_sec"] = durations

    # Video/Image resolution (480p, 720p, 1080p)
    resolutions = np.where(
        np.isin(media_types, ["Video", "Image"]),
        np.random.choice([480, 720, 1080], size=n, p=[0.15, 0.45, 0.40]),
        np.nan,
    )
    assignments["resolution_p"] = resolutions

    # Audio Signal-to-Noise Ratio (dB) for Video/Audio
    audio_snr = np.where(
        np.isin(media_types, ["Video", "Audio"]),
        np.random.normal(loc=24.0, scale=6.0, size=n).round(1),
        np.nan,
    )
    assignments["audio_snr_db"] = audio_snr

    # Save tables
    garments.to_csv(os.path.join(OUT_DIR, "garments.csv"), index=False)
    reviewers.to_csv(os.path.join(OUT_DIR, "reviewers.csv"), index=False)
    assignments.to_csv(os.path.join(OUT_DIR, "assignments.csv"), index=False)

    print(f"Done! Created 3 relational tables in '{OUT_DIR}':")
    print(f" - garments.csv:    {len(garments):,} unique SKUs")
    print(f" - reviewers.csv:   {len(reviewers):,} panel reviewers")
    print(f" - assignments.csv: {len(assignments):,} feedback assignments")


if __name__ == "__main__":
    build_relational_tables()
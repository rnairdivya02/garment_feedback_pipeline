import os
import numpy as np
import pandas as pd

np.random.seed(42)

PROC_DIR = os.path.join("data", "processed")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def run_data_cleaning_audit():
    print("Loading relational tables for anomaly & integrity audit...")
    garments = pd.read_csv(os.path.join(PROC_DIR, "garments.csv"))
    assignments = pd.read_csv(
        os.path.join(PROC_DIR, "assignments.csv"),
        parse_dates=["assigned_date", "due_date", "submitted_date"],
    )

    # Simulate realistic operational entry errors on a copy to test audit rules
    df = assignments.copy()

    # Inject 15 impossible dates (submitted before assigned)
    bad_date_idx = np.random.choice(df.dropna(subset=["submitted_date"]).index, size=15, replace=False)
    df.loc[bad_date_idx, "submitted_date"] = df.loc[bad_date_idx, "assigned_date"] - pd.Timedelta(days=2)

    # Inject 10 duplicate rows
    dup_rows = df.sample(n=10, random_state=42)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Inject 8 orphan garment IDs (SKU not in master garments table)
    orphan_idx = np.random.choice(df.index, size=8, replace=False)
    df.loc[orphan_idx, "garment_id"] = "GAR-9999"

    # --- DETERMINISTIC AUDIT CHECKS ---
    anomalies = []

    # Check 1: Duplicate (garment_id, reviewer_id, assigned_date)
    dup_mask = df.duplicated(subset=["garment_id", "reviewer_id", "assigned_date"], keep="first")
    for idx, row in df[dup_mask].iterrows():
        anomalies.append(
            {
                "assignment_id": row["assignment_id"],
                "garment_id": row["garment_id"],
                "issue_type": "Duplicate Assignment",
                "details": f"Duplicate entry for {row['reviewer_id']} on {row['assigned_date'].date()}",
            }
        )

    # Check 2: Impossible timestamp (submitted_date < assigned_date)
    time_mask = df["submitted_date"].notna() & (df["submitted_date"] < df["assigned_date"])
    for idx, row in df[time_mask].iterrows():
        anomalies.append(
            {
                "assignment_id": row["assignment_id"],
                "garment_id": row["garment_id"],
                "issue_type": "Timestamp Inversion",
                "details": f"Submitted ({row['submitted_date'].date()}) before assigned ({row['assigned_date'].date()})",
            }
        )

    # Check 3: Orphan garment_id (referential integrity check)
    valid_garments = set(garments["garment_id"])
    orphan_mask = ~df["garment_id"].isin(valid_garments)
    for idx, row in df[orphan_mask].iterrows():
        anomalies.append(
            {
                "assignment_id": row["assignment_id"],
                "garment_id": row["garment_id"],
                "issue_type": "Orphan SKU",
                "details": "garment_id missing from master garments table",
            }
        )

    # Check 4: Media metadata consistency (Video/Audio missing duration)
    media_mask = df["media_type"].isin(["Video", "Audio"]) & df["media_duration_sec"].isna()
    for idx, row in df[media_mask].iterrows():
        anomalies.append(
            {
                "assignment_id": row["assignment_id"],
                "garment_id": row["garment_id"],
                "issue_type": "Corrupt Media Metadata",
                "details": f"{row['media_type']} submission missing duration_sec",
            }
        )

    anomaly_df = pd.DataFrame(anomalies)
    anomaly_summary = anomaly_df["issue_type"].value_counts().reset_index()
    anomaly_summary.columns = ["issue_type", "flagged_records"]

    # Remove invalid records to produce a clean dataset for quality scoring
    clean_df = df[~(dup_mask | time_mask | orphan_mask | media_mask)].copy()

    anomaly_df.to_csv(os.path.join(OUT_DIR, "data_integrity_anomalies.csv"), index=False)
    clean_df.to_csv(os.path.join(PROC_DIR, "clean_assignments.csv"), index=False)

    print("\n--- Data Integrity & Anomaly Audit Summary ---")
    print(anomaly_summary.to_string(index=False))
    print(f"\nRemoved {len(df) - len(clean_df)} corrupted/duplicate rows.")
    print(f"Saved {len(clean_df):,} validated records to '{PROC_DIR}/clean_assignments.csv'.")


if __name__ == "__main__":
    run_data_cleaning_audit()
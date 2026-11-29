import os
import pandas as pd

PROC_DIR = os.path.join("data", "processed")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def run_operational_audit():
    print("Loading relational tables...")
    garments = pd.read_csv(os.path.join(PROC_DIR, "garments.csv"))
    reviewers = pd.read_csv(os.path.join(PROC_DIR, "reviewers.csv"))
    assignments = pd.read_csv(
        os.path.join(PROC_DIR, "assignments.csv"),
        parse_dates=["assigned_date", "due_date", "submitted_date"],
    )

    # Merge relational tables (simulating SQL JOINs)
    df = assignments.merge(garments, on="garment_id", how="left").merge(
        reviewers, on="reviewer_id", how="left"
    )

    # 1. Calculate turnaround & SLA status
    df["turnaround_days"] = (df["submitted_date"] - df["assigned_date"]).dt.days
    df["days_past_due"] = (df["submitted_date"] - df["due_date"]).dt.days

    def classify_sla(row):
        if pd.isna(row["submitted_date"]):
            return "Missing / Unsubmitted"
        elif row["days_past_due"] > 0:
            return "Overdue"
        return "On Time"

    df["sla_status"] = df.apply(classify_sla, axis=1)

    # 2. Summary 1: Turnaround & SLA by Garment Department
    dept_summary = (
        df.groupby("department")
        .agg(
            total_assignments=("assignment_id", "count"),
            avg_turnaround_days=("turnaround_days", "mean"),
            overdue_count=("sla_status", lambda s: (s == "Overdue").sum()),
            missing_count=("sla_status", lambda s: (s == "Missing / Unsubmitted").sum()),
        )
        .reset_index()
    )
    dept_summary["avg_turnaround_days"] = dept_summary["avg_turnaround_days"].round(2)
    dept_summary["overdue_rate_pct"] = (
        dept_summary["overdue_count"] / dept_summary["total_assignments"] * 100
    ).round(1)

    # 3. Summary 2: Reviewer Reliability Tier Performance
    tier_summary = (
        df.groupby("reliability_tier")
        .agg(
            total_assignments=("assignment_id", "count"),
            avg_turnaround_days=("turnaround_days", "mean"),
            missing_rate_pct=(
                "sla_status",
                lambda s: (s == "Missing / Unsubmitted").mean() * 100,
            ),
        )
        .reset_index()
    )
    tier_summary["avg_turnaround_days"] = tier_summary["avg_turnaround_days"].round(2)
    tier_summary["missing_rate_pct"] = tier_summary["missing_rate_pct"].round(1)

    # 4. Export Actionable Flag List (Overdue > 5 days or Missing)
    flagged_ops = df[
        (df["sla_status"] == "Missing / Unsubmitted") | (df["days_past_due"] > 5)
    ][
        [
            "assignment_id",
            "garment_id",
            "department",
            "garment_class",
            "sample_status",
            "reviewer_id",
            "region",
            "reliability_tier",
            "sla_status",
            "days_past_due",
        ]
    ].sort_values(by=["sla_status", "days_past_due"], ascending=[True, False])

    # Save operational reports
    dept_summary.to_csv(os.path.join(OUT_DIR, "ops_department_summary.csv"), index=False)
    tier_summary.to_csv(os.path.join(OUT_DIR, "ops_reviewer_tier_summary.csv"), index=False)
    flagged_ops.to_csv(os.path.join(OUT_DIR, "ops_action_items.csv"), index=False)

    print("\n--- SLA & Turnaround by Department ---")
    print(dept_summary.to_string(index=False))
    print("\n--- Performance by Reviewer Tier ---")
    print(tier_summary.to_string(index=False))
    print(f"\nExported {len(flagged_ops):,} high-priority operational follow-ups to '{OUT_DIR}/ops_action_items.csv'.")


if __name__ == "__main__":
    run_operational_audit()
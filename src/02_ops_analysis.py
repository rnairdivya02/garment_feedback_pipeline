
import os
import pandas as pd
import numpy as np

PROC_DIR = os.path.join("data", "processed")
OUT_DIR = "outputs"

os.makedirs(OUT_DIR, exist_ok=True)


def run_operational_audit():

    print("Loading relational tables...")

    garments = pd.read_csv(
        os.path.join(PROC_DIR, "garments.csv")
    )

    assignments = pd.read_csv(
        os.path.join(PROC_DIR, "assignments.csv"),
        parse_dates=[
            "assigned_date",
            "due_date",
            "submitted_date"
        ],
    )

    # --------------------------------------------------
    # 1. DATA INTEGRITY CHECK
    # --------------------------------------------------

    print("\n========== DATA INTEGRITY CHECK ==========")

    print("Assignments before merging:", len(assignments))

    df = assignments.merge(
        garments,
        on="garment_id",
        how="left",
        validate="many_to_one",
        indicator="garment_merge"
    )

    unmatched_garments = (
        df["garment_merge"] == "left_only"
    ).sum()

    df = df.drop(columns=["garment_merge"])

    print("Assignments after merging:", len(df))
    print("Unmatched garment IDs:", unmatched_garments)

    if len(df) != len(assignments):
        raise ValueError(
            "Unexpected change in assignment count after merging."
        )

    if unmatched_garments > 0:
        raise ValueError(
            "Some assignments do not have matching garment records."
        )

    df["department"] = df["department"].fillna("Unknown")

    # --------------------------------------------------
    # 2. TURNAROUND AND SLA CALCULATIONS
    # --------------------------------------------------

    df["turnaround_days"] = (
        df["submitted_date"] - df["assigned_date"]
    ).dt.days

    df["days_past_due"] = (
        df["submitted_date"] - df["due_date"]
    ).dt.days

    submitted = df["submitted_date"].notna()
    valid_due_date = df["due_date"].notna()

    conditions = [
        ~submitted,

        submitted
        & ~valid_due_date,

        submitted
        & valid_due_date
        & (df["submitted_date"] > df["due_date"]),

        submitted
        & valid_due_date
        & (df["submitted_date"] <= df["due_date"])
    ]

    statuses = [
        "Unsubmitted",
        "Submitted - Due Date Missing",
        "Overdue",
        "On Time"
    ]

    df["sla_status"] = np.select(
        conditions,
        statuses,
        default="Requires Review"
    )

    df["is_overdue"] = (
        df["sla_status"] == "Overdue"
    )

    # --------------------------------------------------
    # 3. DEPARTMENT-LEVEL OPERATIONAL SUMMARY
    # --------------------------------------------------

    dept_summary = (
        df.groupby("department")
        .agg(
            total_assignments=("assignment_id", "size"),

            submitted_count=("submitted_date", "count"),

            avg_turnaround_days=("turnaround_days", "mean"),

            overdue_count=("is_overdue", "sum"),

            unsubmitted_count=(
                "submitted_date",
                lambda s: s.isna().sum()
            ),

            missing_due_date_count=(
                "due_date",
                lambda s: s.isna().sum()
            )
        )
        .reset_index()
    )

    # Calculate submitted assignments with valid due dates.

    valid_submissions = df[
        df["submitted_date"].notna()
        & df["due_date"].notna()
    ]

    submitted_overdue = (
        valid_submissions
        .groupby("department")["is_overdue"]
        .agg(
            submitted_overdue_count="sum",
            valid_submitted_count="count"
        )
        .reset_index()
    )

    dept_summary = dept_summary.merge(
        submitted_overdue,
        on="department",
        how="left",
        validate="one_to_one"
    )

    dept_summary["submitted_overdue_rate_pct"] = (
        dept_summary["submitted_overdue_count"]
        / dept_summary["valid_submitted_count"]
        * 100
    ).round(1)

    dept_summary["avg_turnaround_days"] = (
        dept_summary["avg_turnaround_days"].round(2)
    )

    dept_summary = dept_summary.drop(
        columns=[
            "submitted_overdue_count",
            "valid_submitted_count"
        ]
    )

    # --------------------------------------------------
    # 4. OVERALL OPERATIONAL KPIs
    # --------------------------------------------------

    total_assignments = len(df)

    total_submitted = submitted.sum()

    total_unsubmitted = total_assignments - total_submitted

    total_overdue = df["is_overdue"].sum()

    total_valid_submitted = len(valid_submissions)

    completion_rate = (
        total_submitted / total_assignments * 100
        if total_assignments else 0
    )

    overdue_rate = (
        total_overdue / total_valid_submitted * 100
        if total_valid_submitted else 0
    )

    print("\n========== OVERALL OPERATIONAL KPIs ==========")

    print("Total assignments:", f"{total_assignments:,}")

    print("Submitted assignments:", f"{total_submitted:,}")

    print("Unsubmitted assignments:", f"{total_unsubmitted:,}")

    print("Overdue assignments:", f"{total_overdue:,}")

    print(
        "Submitted assignments with valid due dates:",
        f"{total_valid_submitted:,}"
    )

    print(f"Completion rate: {completion_rate:.2f}%")

    print(f"Overdue rate among valid submissions: {overdue_rate:.2f}%")

    # --------------------------------------------------
    # 5. OPERATIONAL ACTION ITEMS
    # --------------------------------------------------

    overdue_flag = df["sla_status"] == "Overdue"

    unsubmitted_flag = df["sla_status"] == "Unsubmitted"

    missing_due_flag = (
        df["sla_status"] == "Submitted - Due Date Missing"
    )

    flagged_ops = df[
        overdue_flag | unsubmitted_flag | missing_due_flag
    ].copy()

    flagged_ops["priority_reason"] = np.select(
        [
            flagged_ops["sla_status"] == "Overdue",

            flagged_ops["sla_status"] == "Unsubmitted",

            flagged_ops["sla_status"] == "Submitted - Due Date Missing"
        ],
        [
            "Completed After SLA Deadline",

            "Submission Status Requires Follow-up",

            "Missing Due Date - Data Review Required"
        ],
        default="Review Required"
    )

    flagged_ops["priority"] = np.select(
        [
            flagged_ops["sla_status"] == "Overdue",

            flagged_ops["sla_status"] == "Unsubmitted",

            flagged_ops["sla_status"] == "Submitted - Due Date Missing"
        ],
        [
            "High",
            "Medium",
            "Medium"
        ],
        default="Review"
    )

    flagged_ops = flagged_ops[
        [
            "assignment_id",
            "garment_id",
            "department",
            "garment_class",
            "sample_status",
            "reviewer_id",
            "assigned_date",
            "due_date",
            "submitted_date",
            "sla_status",
            "days_past_due",
            "priority",
            "priority_reason"
        ]
    ].sort_values(
        by=["priority", "days_past_due"],
        ascending=[True, False],
        na_position="last"
    )

    # --------------------------------------------------
    # 6. EXPORT REPORTS
    # --------------------------------------------------

    dept_summary.to_csv(
        os.path.join(OUT_DIR, "ops_department_summary.csv"),
        index=False
    )

    flagged_ops.to_csv(
        os.path.join(OUT_DIR, "ops_action_items.csv"),
        index=False
    )

    df.to_csv(
        os.path.join(OUT_DIR, "ops_assignment_details.csv"),
        index=False
    )

    # --------------------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n--- SLA & Turnaround by Department ---")

    print(
        dept_summary.to_string(index=False)
    )

    print(
        f"\nExported {len(flagged_ops):,} operational "
        f"follow-ups to '{OUT_DIR}/ops_action_items.csv'."
    )

    print(
        "\nExported detailed assignment report to "
        f"'{OUT_DIR}/ops_assignment_details.csv'."
    )


if __name__ == "__main__":
    run_operational_audit()

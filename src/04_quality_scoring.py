import os
import re
import pandas as pd

PROC_DIR = os.path.join("data", "processed")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

GARMENT_KEYWORDS = {
    "fit", "fits", "sizing", "size", "fabric", "material", "stitching",
    "seam", "color", "colour", "wash", "length", "soft", "stretch",
    "drape", "lining", "zipper", "button", "shrink", "comfortable",
    "tight", "loose", "flattering", "sheer", "thick", "thin"
}


def score_submission(row):
    score = 0
    flags = []

    text = str(row["review_text"]) if pd.notna(row["review_text"]) else ""
    title = str(row["review_title"]) if pd.notna(row["review_title"]) else ""
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    word_count = len(words)

    # 1. Text Completeness & Depth (Max 35 pts)
    if word_count >= 35:
        score += 35
    elif word_count >= 15:
        score += 22
    elif word_count >= 5:
        score += 10
        flags.append("Brief text")
    else:
        flags.append("Missing/trivial text")

    # 2. Garment Domain Specificity (Max 25 pts)
    matched_terms = set(words).intersection(GARMENT_KEYWORDS)
    if len(matched_terms) >= 3:
        score += 25
    elif len(matched_terms) == 2:
        score += 18
    elif len(matched_terms) == 1:
        score += 10
    else:
        flags.append("No garment attributes mentioned")

    # 3. Rating vs. Recommendation Consistency (Max 20 pts)
    rating = row["rating"]
    rec = row["recommended"]
    consistent = (rating >= 4 and rec == 1) or (rating <= 2 and rec == 0) or (rating == 3)
    if consistent:
        score += 20
    else:
        flags.append(f"Rating ({rating}★) conflicts with recommended ({rec})")

    # 4. Multimedia Technical Check (Max 20 pts)
    m_type = row["media_type"]
    if m_type == "Text":
        if len(title.strip()) > 0:
            score += 20
        else:
            score += 10
            flags.append("Missing review title")
    elif m_type == "Image":
        if row["resolution_p"] >= 720:
            score += 20
        else:
            score += 5
            flags.append(f"Low image resolution ({int(row['resolution_p'])}p)")
    elif m_type in ("Video", "Audio"):
        dur_ok = pd.notna(row["media_duration_sec"]) and row["media_duration_sec"] >= 5.0
        snr_ok = pd.notna(row["audio_snr_db"]) and row["audio_snr_db"] >= 18.0
        res_ok = True if m_type == "Audio" else (pd.notna(row["resolution_p"]) and row["resolution_p"] >= 720)

        if dur_ok and snr_ok and res_ok:
            score += 20
        elif dur_ok and (snr_ok or res_ok):
            score += 10
            flags.append("Suboptimal audio/video quality")
        else:
            flags.append("Failed media threshold (duration/SNR/res)")

    # Tier classification
    if score >= 75:
        tier = "High Quality"
    elif score >= 50:
        tier = "Needs Review"
    else:
        tier = "Reject / Low Quality"

    flag_str = "; ".join(flags) if flags else "Pass"
    return pd.Series([word_count, len(matched_terms), score, tier, flag_str])


def run_quality_scoring():
    print("Loading validated assignments for quality scoring...")
    df = pd.read_csv(os.path.join(PROC_DIR, "clean_assignments.csv"))

    df[["word_count", "domain_keyword_hits", "quality_score", "quality_tier", "audit_flags"]] = df.apply(
        score_submission, axis=1
    )

    # Save full scored dataset locally for ML benchmark & charting
    scored_path = os.path.join(PROC_DIR, "scored_assignments.csv")
    df.to_csv(scored_path, index=False)

    # Summary 1: Overall Quality Tier Distribution
    tier_dist = df["quality_tier"].value_counts().reset_index()
    tier_dist.columns = ["quality_tier", "submission_count"]
    tier_dist["share_pct"] = (tier_dist["submission_count"] / len(df) * 100).round(1)

    # Summary 2: Quality Breakdown by Media Type
    media_summary = (
        df.groupby("media_type")
        .agg(
            total_submissions=("assignment_id", "count"),
            avg_quality_score=("quality_score", "mean"),
            high_quality_pct=("quality_tier", lambda s: (s == "High Quality").mean() * 100),
            reject_pct=("quality_tier", lambda s: (s == "Reject / Low Quality").mean() * 100),
        )
        .reset_index()
    )
    media_summary["avg_quality_score"] = media_summary["avg_quality_score"].round(1)
    media_summary["high_quality_pct"] = media_summary["high_quality_pct"].round(1)
    media_summary["reject_pct"] = media_summary["reject_pct"].round(1)

    tier_dist.to_csv(os.path.join(OUT_DIR, "quality_tier_summary.csv"), index=False)
    media_summary.to_csv(os.path.join(OUT_DIR, "quality_by_media_summary.csv"), index=False)

    print("\n--- Overall Feedback Quality Distribution ---")
    print(tier_dist.to_string(index=False))
    print("\n--- Quality Performance by Media Type ---")
    print(media_summary.to_string(index=False))
    print(f"\nSaved scored records to '{scored_path}' and summary CSVs to '{OUT_DIR}/'.")


if __name__ == "__main__":
    run_quality_scoring()
import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

PROC_DIR = os.path.join("data", "processed")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

POS_LEXICON = {
    "love", "loved", "great", "perfect", "flattering", "soft", "comfortable",
    "comfy", "beautiful", "cute", "nice", "amazing", "recommend", "well", "true"
}
NEG_LEXICON = {
    "cheap", "tight", "loose", "itchy", "scratchy", "shrink", "shrank",
    "awkward", "weird", "disappointed", "disappointing", "return", "returned",
    "poor", "bad", "unflattering", "sheer", "thin", "huge", "small"
}


def rule_based_predict(texts):
    preds = []
    for text in texts:
        words = re.findall(r"\b[a-zA-Z]+\b", str(text).lower())
        pos_hits = sum(1 for w in words if w in POS_LEXICON)
        neg_hits = sum(1 for w in words if w in NEG_LEXICON)
        preds.append(1 if pos_hits >= neg_hits else 0)
    return preds


def run_ml_benchmark():
    print("Loading scored assignments for ML tool evaluation...")
    df = pd.read_csv(os.path.join(PROC_DIR, "scored_assignments.csv"))

    # Keep non-empty text reviews with clear positive (4-5) or negative (1-2) ground truth
    bench_df = df[df["review_text"].notna() & (df["rating"] != 3)].copy()
    bench_df["ground_truth"] = (bench_df["rating"] >= 4).astype(int)

    X = bench_df["review_text"].astype(str)
    y = bench_df["ground_truth"]

    # 80/20 stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    results = []

    # --- Tool 1: Rule-Based Domain Lexicon ---
    y_pred_rule = rule_based_predict(X_test)
    p_r, r_r, f1_r, _ = precision_recall_fscore_support(
        y_test, y_pred_rule, average="weighted", zero_division=0
    )
    acc_r = accuracy_score(y_test, y_pred_rule)
    results.append(
        {
            "model_tool": "Rule-Based Domain Lexicon",
            "accuracy": round(acc_r, 4),
            "weighted_precision": round(p_r, 4),
            "weighted_recall": round(r_r, 4),
            "weighted_f1": round(f1_r, 4),
        }
    )

    # --- Tool 2: TF-IDF (1-2 ngrams) + Logistic Regression ---
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=10000, stop_words="english"
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_train_vec, y_train)
    y_pred_ml = clf.predict(X_test_vec)

    p_m, r_m, f1_m, _ = precision_recall_fscore_support(
        y_test, y_pred_ml, average="weighted", zero_division=0
    )
    acc_m = accuracy_score(y_test, y_pred_ml)
    results.append(
        {
            "model_tool": "TF-IDF + Logistic Regression",
            "accuracy": round(acc_m, 4),
            "weighted_precision": round(p_m, 4),
            "weighted_recall": round(r_m, 4),
            "weighted_f1": round(f1_m, 4),
        }
    )

    results_df = pd.DataFrame(results)
    out_path = os.path.join(OUT_DIR, "ml_benchmark_comparison.csv")
    results_df.to_csv(out_path, index=False)

    print(f"\nEvaluated on {len(X_test):,} held-out garment reviews:")
    print(results_df.to_string(index=False))
    print(f"\nSaved ML benchmark comparison to '{out_path}'.")


if __name__ == "__main__":
    run_ml_benchmark()
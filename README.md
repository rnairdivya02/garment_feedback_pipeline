# Multimodal Garment Feedback & Inventory Audit Pipeline

An end-to-end Python data operations, quality assurance, and NLP evaluation pipeline built to structure physical garment sample tracking, audit submission integrity, score multimodal feedback quality (text, image, video, audio), and benchmark ML sentiment classifiers.

---

## Architecture & Pipeline Workflow

```text
data/raw_reviews.csv
       │
       ▼
[1] src/01_build_schema.py      ──► Relational Tables: garments (1,199 SKUs), reviewers (600), assignments (23,472)
       │
       ▼
[2] src/02_ops_analysis.py      ──► SLA Turnaround Audit & Actionable Escalation Log (1,210 follow-ups)
       │
       ▼
[3] src/03_data_cleaning.py     ──► Deterministic Integrity Checks (Timestamp inversions, duplicates, orphan SKUs)
       │
       ▼
[4] src/04_quality_scoring.py   ──► 100-Point Multimodal Quality Rubric (Text depth, garment terms, media specs)
       │
       ▼
[5] src/05_ml_benchmark.py      ──► Ground-Truth NLP Benchmark (Lexicon vs. TF-IDF + Logistic Regression)
       │
       ▼
[6] src/06_generate_visuals.py  ──► Executive Matplotlib Visuals (outputs/*.png)
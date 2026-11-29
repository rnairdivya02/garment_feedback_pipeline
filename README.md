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

## Data Sources & Simulation Methodology

To replicate a complete garment sampling and feedback QA operation without exposing proprietary company logs, this pipeline combines **real public e-commerce review data** with a **deterministic operational simulation layer** (`np.random.seed(42)` in `src/01_build_schema.py`):

* **Empirical Base Data (`data/raw_reviews.csv`):** Supplies authentic garment product hierarchies (`Division`, `Department`, `Class`), `Clothing ID` SKUs, reviewer `Age`, `Review Title`, `Review Text`, `Rating`, and `Recommended IND` across `23,472` valid records—directly powering the text quality rubric (`04_quality_scoring.py`) and the supervised NLP sentiment benchmark (`05_ml_benchmark.py`).

* **Simulated Operational Layer (`data/processed/`):** Models internal logistics fields unavailable in public retail datasets—specifically `assigned_date`, `due_date` (7-day SLA), `submitted_date` (~5% unsubmitted), reviewer reliability tiers (`Gold`, `Standard`, `Probation`), and multimodal capture specs (`media_type`, `resolution_p`, `media_duration_sec`, `audio_snr_db`)—enabling end-to-end SLA bottleneck tracking (`02_ops_analysis.py`), referential integrity auditing (`03_data_cleaning.py`), and technical media QA checks.
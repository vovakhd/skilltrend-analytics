# SkillTrend Analytics — Step 6 Prototype (BDIT4DA)

Local demonstration prototype for **SkillTrend Analytics**: NLP-based Resume Parsing, GDPR PII Redaction, Skill Gap Analysis, Batch Market Trends, and Ground-Truth Evaluation.

## Project Structure
- `app.py` — Multi-page Streamlit web dashboard (3 tabs)
- `model.py` — PyTorch + HuggingFace BERT NER (`dslim/bert-base-NER`) & IT Skill Taxonomy engine
- `parser.py` — Digital PDF/TXT reader, GDPR PII masking, and Kaggle/Built-in dataset loader
- `evaluator.py` — Batch processing, real Precision/Recall/F1 metrics, and throughput measurement
- `data/sample_resumes.json` — Built-in 15-resume annotated benchmark dataset
- `logs/pipeline.log` — Runtime audit logs (auto-generated on first run)

## Quick Start (Windows PowerShell)
```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Optional: Using the Kaggle Dataset
1. Download **Resume Entities for NER** from Kaggle (`Entity Recognition in Resumes.json`).
2. Place `Entity Recognition in Resumes.json` inside the `data/` folder.
3. Restart `streamlit run app.py` — the app will automatically detect and load all ~220 annotated resumes.

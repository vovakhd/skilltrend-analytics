"""
parser.py — Document ingestion, GDPR PII masking, and dataset loader for SkillTrend Analytics.
Supports:
  - Digital PDF & TXT resume uploads (via pypdf)
  - Automatic GDPR PII redaction (email, phone numbers, personal URLs)
  - Kaggle "Resume Entities for NER" JSONL dataset OR built-in 15-resume benchmark
"""

import json
import os
import re
from typing import Dict, List, Tuple

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


# Regex patterns for GDPR PII redaction
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[\s\-\.]?)?(?:\(?\d{2,4}\)?[\s\-\.]?)\d{3}[\s\-\.]?\d{2,4}[\s\-\.]?\d{0,4}")
URL_PATTERN = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com|t\.me)/[A-Za-z0-9_\-\./]+", re.IGNORECASE)


def extract_text_from_upload(uploaded_file) -> str:
    """Extract raw text from an uploaded Streamlit file (PDF or TXT)."""
    filename = uploaded_file.name.lower()
    if filename.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    if filename.endswith(".pdf"):
        if not PYPDF_AVAILABLE:
            raise RuntimeError("pypdf is not installed. Run: pip install pypdf")
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    raise ValueError(f"Unsupported file format: {uploaded_file.name}. Please upload PDF or TXT.")


def mask_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Redact Personally Identifiable Information (PII) to align with GDPR Art. 25 (Data Minimization).
    Returns (masked_text, audit_counts).
    """
    emails = EMAIL_PATTERN.findall(text)
    masked = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)

    urls = URL_PATTERN.findall(masked)
    masked = URL_PATTERN.sub("[PROFILE_URL_REDACTED]", masked)

    # Filter phone matches to strings containing at least 7 digits so years like "2024-2026" aren't masked
    phone_count = 0

    def _replace_phone(match):
        nonlocal phone_count
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) >= 9:
            phone_count += 1
            return "[PHONE_REDACTED]"
        return match.group(0)

    masked = PHONE_PATTERN.sub(_replace_phone, masked)

    audit = {
        "emails_redacted": len(emails),
        "phones_redacted": phone_count,
        "urls_redacted": len(urls),
        "total_pii_redacted": len(emails) + phone_count + len(urls),
    }
    return masked, audit


def _parse_kaggle_jsonl(filepath: str) -> List[Dict]:
    """
    Parse Kaggle 'Resume Entities for NER' (Entity Recognition in Resumes.json).
    Each line is a JSON object with 'content' and 'annotation'.
    """
    records = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            content = item.get("content", "")
            annotations = item.get("annotation") or []
            raw_skill_chunks = []
            for ann in annotations:
                labels = ann.get("label") or []
                if any("skill" in lbl.lower() for lbl in labels):
                    for pt in ann.get("points") or []:
                        if pt.get("text"):
                            raw_skill_chunks.append(pt["text"])
            records.append({
                "id": f"KAGGLE-{idx:03d}",
                "role": "Kaggle Resume Sample",
                "text": content,
                "ground_truth_raw_text": " ".join(raw_skill_chunks),
                "ground_truth_skills": [],  # Normalized dynamically by evaluator using taxonomy
            })
    return records


def load_benchmark_dataset(base_dir: str = ".") -> Tuple[List[Dict], str]:
    """
    Loads Kaggle 'Entity Recognition in Resumes.json' if present in ./data/ or project root.
    Otherwise falls back to the built-in 15-resume annotated benchmark in ./data/sample_resumes.json.
    """
    kaggle_candidates = [
        os.path.join(base_dir, "data", "Entity Recognition in Resumes.json"),
        os.path.join(base_dir, "Entity Recognition in Resumes.json"),
    ]
    for path in kaggle_candidates:
        if os.path.exists(path):
            records = _parse_kaggle_jsonl(path)
            if records:
                return records, f"Kaggle Dataset ({len(records)} resumes)"

    sample_path = os.path.join(base_dir, "data", "sample_resumes.json")
    with open(sample_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    return records, f"Built-in Benchmark ({len(records)} annotated resumes)"

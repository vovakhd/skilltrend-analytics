"""
model.py — NLP Resume Parsing & Skill Gap Analysis engine for SkillTrend Analytics.
Uses HuggingFace Transformers + PyTorch (dslim/bert-base-NER) for token-level NER extraction,
combined with a normalized IT Skill Taxonomy for deterministic skill matching and gap analysis.
"""

import logging
import os
import re
import time
from typing import Dict, List, Tuple

# Configure structured pipeline logging (used in Section 5 Evaluation)
os.makedirs("logs", exist_ok=True)
logger = logging.getLogger("SkillTrendPipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join("logs", "pipeline.log"), encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

# Curated IT Skill Taxonomy: Canonical Name -> list of regex/alias variations
SKILL_TAXONOMY: Dict[str, List[str]] = {
    # Languages
    "Python": ["python"],
    "SQL": ["sql"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "C++": ["c\+\+"],
    "C#": ["c#"],
    "Bash": ["bash", "shell scripting"],
    "Scala": ["scala"],
    "R": ["\br\b"],
    # ML / AI / NLP / CV
    "PyTorch": ["pytorch"],
    "TensorFlow": ["tensorflow"],
    "HuggingFace": ["huggingface", "hugging face"],
    "Scikit-Learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision"],
    "OpenCV": ["opencv"],
    "OCR": ["ocr", "pytesseract", "tesseract"],
    "BERT": ["bert"],
    "RoBERTa": ["roberta"],
    "spaCy": ["spacy"],
    "MLflow": ["mlflow"],
    # Data Engineering & Big Data
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Apache Spark": ["apache spark", "spark"],
    "PySpark": ["pyspark"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "Hadoop": ["hadoop"],
    "ETL": ["etl"],
    "dbt": ["dbt"],
    # Cloud & DevOps
    "AWS": ["aws", "amazon web services"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Azure": ["azure", "microsoft azure"],
    "S3": ["amazon s3", "aws s3", "\bs3\b"],
    "SageMaker": ["sagemaker", "amazon sagemaker"],
    "Redshift": ["redshift", "amazon redshift"],
    "ECS": ["ecs", "fargate", "ecs fargate"],
    "BigQuery": ["bigquery", "google bigquery"],
    "Snowflake": ["snowflake"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Linux": ["linux"],
    "Git": ["git", "github"],
    "CI/CD": ["ci/cd", "cicd", "github actions", "jenkins"],
    # Databases & Web/BI
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb"],
    "Redis": ["redis"],
    "NoSQL": ["nosql"],
    "FastAPI": ["fastapi"],
    "Django": ["django"],
    "Flask": ["flask"],
    "Streamlit": ["streamlit"],
    "React": ["react", "reactjs"],
    "Node.js": ["node\.js", "nodejs"],
    "Spring Boot": ["spring boot"],
    "REST API": ["rest api", "restful"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Excel": ["excel"],
    # Governance & Compliance
    "GDPR": ["gdpr"],
    "Data Governance": ["data governance"],
}

SKILL_CATEGORIES: Dict[str, List[str]] = {
    "Programming Languages": ["Python", "SQL", "Java", "JavaScript", "TypeScript", "C++", "C#", "Bash", "Scala", "R"],
    "ML / AI / NLP / CV": ["PyTorch", "TensorFlow", "HuggingFace", "Scikit-Learn", "Machine Learning", "Deep Learning", "NLP", "Computer Vision", "OpenCV", "OCR", "BERT", "RoBERTa", "spaCy", "MLflow"],
    "Big Data & ETL": ["Pandas", "NumPy", "Apache Spark", "PySpark", "Kafka", "Airflow", "Hadoop", "ETL", "dbt"],
    "Cloud & DevOps": ["AWS", "GCP", "Azure", "S3", "SageMaker", "Redshift", "ECS", "BigQuery", "Snowflake", "Docker", "Kubernetes", "Terraform", "Linux", "Git", "CI/CD"],
    "Databases, Web & BI": ["PostgreSQL", "MySQL", "MongoDB", "Redis", "NoSQL", "FastAPI", "Django", "Flask", "Streamlit", "React", "Node.js", "Spring Boot", "REST API", "Tableau", "Power BI", "Excel"],
    "Governance & Security": ["GDPR", "Data Governance"],
}


def extract_skills_from_text_taxonomy(text: str) -> List[str]:
    """Deterministic taxonomy extractor with word-boundary matching (handles C++, C#, Node.js safely)."""
    found = set()
    lower_text = text.lower()
    for canonical, aliases in SKILL_TAXONOMY.items():
        for alias in aliases:
            if alias.startswith("\b") or "+" in alias or "#" in alias or "." in alias:
                pattern = alias if alias.startswith("\b") else rf"(?<!\w){alias}(?!\w)"
            else:
                pattern = rf"\b{re.escape(alias)}\b"
            if re.search(pattern, lower_text):
                found.add(canonical)
                break
    return sorted(found)


class SkillAnalyzer:
    """
    Hybrid NLP Engine:
    1. Runs HuggingFace PyTorch NER pipeline (dslim/bert-base-NER) to extract named entities (ORG, MISC, LOC, PER).
    2. Runs normalized IT Skill Taxonomy extraction over both raw text and NER tokens.
    3. Gracefully falls back to lightweight taxonomy mode if PyTorch/Transformers are unavailable.
    """

    def __init__(self, model_name: str = "dslim/bert-base-NER", use_transformer: bool = True):
        self.model_name = model_name
        self.ner_pipeline = None
        self.backend_status = "Lightweight Taxonomy Mode (PyTorch/Transformers not loaded)"
        self.device_label = "CPU"

        if use_transformer:
            try:
                import torch
                from transformers import pipeline

                device = 0 if torch.cuda.is_available() else -1
                self.device_label = "CUDA GPU" if device == 0 else "CPU"
                self.ner_pipeline = pipeline(
                    "ner",
                    model=model_name,
                    aggregation_strategy="simple",
                    device=device,
                )
                self.backend_status = f"PyTorch + HuggingFace ({model_name}) on {self.device_label}"
                logger.info("Initialized NLP backend: %s", self.backend_status)
            except Exception as exc:
                self.backend_status = f"Fallback Taxonomy Mode ({type(exc).__name__})"
                logger.warning("Could not load HuggingFace model (%s). Using fallback mode.", exc)

    def extract_entities_and_skills(self, text: str) -> Dict:
        """Run full inference on resume text and return NER entities, normalized skills, and latency."""
        start_time = time.perf_counter()
        ner_entities = []

        if self.ner_pipeline is not None and text.strip():
            # BERT max sequence length is 512 tokens; slice into safe character chunks (~1500 chars)
            chunks = [text[i : i + 1500] for i in range(0, min(len(text), 4500), 1500)]
            seen = set()
            for chunk in chunks:
                raw_ents = self.ner_pipeline(chunk)
                for ent in raw_ents:
                    word = ent.get("word", "").strip()
                    group = ent.get("entity_group", "MISC")
                    score = round(float(ent.get("score", 0.0)), 4)
                    key = (word.lower(), group)
                    if len(word) > 1 and key not in seen:
                        seen.add(key)
                        ner_entities.append({
                            "Entity": word,
                            "Label": group,
                            "Confidence": score,
                        })

        extracted_skills = extract_skills_from_text_taxonomy(text)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        logger.info(
            "Parsed resume (%d chars) | skills=%d | ner_entities=%d | latency=%.2fms",
            len(text),
            len(extracted_skills),
            len(ner_entities),
            latency_ms,
        )

        return {
            "skills": extracted_skills,
            "ner_entities": ner_entities,
            "latency_ms": latency_ms,
        }

    def calculate_gap(self, resume_skills: List[str], job_skills: List[str]) -> Dict:
        """Compute match score, matched skills, and missing skills (Skill Gap)."""
        resume_map = {s.lower(): s for s in resume_skills}
        job_map = {s.lower(): s for s in job_skills}

        matched_keys = sorted(set(resume_map.keys()).intersection(job_map.keys()))
        missing_keys = sorted(set(job_map.keys()).difference(resume_map.keys()))
        extra_keys = sorted(set(resume_map.keys()).difference(job_map.keys()))

        matches = [job_map[k] for k in matched_keys]
        missing = [job_map[k] for k in missing_keys]
        extra = [resume_map[k] for k in extra_keys]

        match_score = round((len(matches) / len(job_map)) * 100, 1) if job_map else 0.0

        return {
            "match_score": match_score,
            "matches": matches,
            "missing": missing,
            "additional_skills": extra,
        }

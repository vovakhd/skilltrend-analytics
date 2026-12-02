"""
evaluator.py — Real batch evaluation, Precision/Recall/F1 computation, and market trend aggregation.
"""

import time
from collections import Counter
from typing import Dict, List

import pandas as pd
from model import SKILL_CATEGORIES, SkillAnalyzer, extract_skills_from_text_taxonomy, logger
from parser import mask_pii


def evaluate_batch(
    analyzer: SkillAnalyzer,
    dataset: List[Dict],
    limit: int = 15,
    apply_pii_mask: bool = True,
    run_ner_in_batch: bool = False,
) -> Dict:
    """
    Evaluate extraction accuracy (Precision, Recall, F1) and throughput on N resumes.
    If run_ner_in_batch=False, runs fast taxonomy extraction for large batches to keep UI responsive;
    if True, runs full PyTorch BERT NER inference on every resume.
    """
    subset = dataset[:limit]
    rows = []
    skill_counter = Counter()
    total_tp = total_fp = total_fn = 0
    total_pii_redacted = 0

    batch_start = time.perf_counter()

    for rec in subset:
        text = rec.get("text", "")
        if apply_pii_mask:
            text, audit = mask_pii(text)
            total_pii_redacted += audit["total_pii_redacted"]

        t0 = time.perf_counter()
        if run_ner_in_batch:
            res = analyzer.extract_entities_and_skills(text)
            pred_skills = res["skills"]
            latency_ms = res["latency_ms"]
        else:
            pred_skills = extract_skills_from_text_taxonomy(text)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        for s in pred_skills:
            skill_counter[s] += 1

        # Determine ground truth skills (either pre-annotated or normalized from Kaggle raw skill spans)
        gt_skills = rec.get("ground_truth_skills") or []
        if not gt_skills and rec.get("ground_truth_raw_text"):
            gt_skills = extract_skills_from_text_taxonomy(rec["ground_truth_raw_text"])

        pred_set = {s.lower() for s in pred_skills}
        gt_set = {s.lower() for s in gt_skills}

        tp = len(pred_set & gt_set)
        fp = len(pred_set - gt_set)
        fn = len(gt_set - pred_set)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        rows.append({
            "Resume ID": rec.get("id", "N/A"),
            "Role": rec.get("role", "Unknown"),
            "Extracted Skills": len(pred_skills),
            "Ground Truth Skills": len(gt_skills),
            "Precision": round(precision, 3),
            "Recall": round(recall, 3),
            "F1-Score": round(f1, 3),
            "Latency (ms)": latency_ms,
        })

    total_time_sec = max(time.perf_counter() - batch_start, 1e-6)
    throughput = round(len(subset) / total_time_sec, 2)

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r) / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    logger.info(
        "Batch evaluation complete | n=%d | micro_P=%.3f | micro_R=%.3f | micro_F1=%.3f | throughput=%.2f res/s",
        len(subset),
        micro_p,
        micro_r,
        micro_f1,
        throughput,
    )

    # Category aggregation
    category_counts = {}
    for cat, cat_skills in SKILL_CATEGORIES.items():
        category_counts[cat] = sum(skill_counter.get(s, 0) for s in cat_skills)

    return {
        "results_df": pd.DataFrame(rows),
        "micro_precision": round(micro_p, 3),
        "micro_recall": round(micro_r, 3),
        "micro_f1": round(micro_f1, 3),
        "total_time_sec": round(total_time_sec, 3),
        "throughput_rps": throughput,
        "total_pii_redacted": total_pii_redacted,
        "top_skills_df": pd.DataFrame(skill_counter.most_common(15), columns=["Skill", "Count"]),
        "category_df": pd.DataFrame(list(category_counts.items()), columns=["Category", "Mentions"]),
    }

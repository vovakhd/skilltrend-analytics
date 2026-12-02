"""
app.py — SkillTrend Analytics Interactive Prototype Dashboard (BDIT4DA Step 6 DevDemo).
Run locally with: streamlit run app.py
"""

import json
import os

import pandas as pd
import streamlit as st
from evaluator import evaluate_batch
from model import SKILL_TAXONOMY, SkillAnalyzer
from parser import extract_text_from_upload, load_benchmark_dataset, mask_pii

st.set_page_config(
    page_title="SkillTrend Analytics — DevDemo",
    page_icon="📊",
    layout="wide",
)

TARGET_JOBS = {
    "AI / ML Engineer": ["Python", "PyTorch", "HuggingFace", "AWS", "Docker", "Machine Learning", "NLP", "SQL"],
    "Big Data Engineer": ["Python", "Apache Spark", "PySpark", "Kafka", "AWS", "S3", "Redshift", "SQL", "Airflow", "Docker"],
    "Data Analyst": ["Python", "Pandas", "SQL", "Tableau", "Power BI", "BigQuery", "Streamlit"],
    "Backend Python Engineer": ["Python", "FastAPI", "PostgreSQL", "Docker", "AWS", "REST API", "Git", "Linux"],
    "MLOps / Cloud Engineer": ["AWS", "Docker", "Kubernetes", "Terraform", "PyTorch", "SageMaker", "CI/CD", "Linux"],
}


@st.cache_resource
def get_analyzer():
    return SkillAnalyzer(model_name="dslim/bert-base-NER", use_transformer=True)


@st.cache_data
def get_dataset():
    return load_benchmark_dataset(".")


def main():
    analyzer = get_analyzer()
    dataset, dataset_label = get_dataset()

    # --- SIDEBAR ---
    st.sidebar.title("SkillTrend Analytics")
    st.sidebar.caption("BDIT4DA Course Project • DevDemo Prototype")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Resume Parser & Skill Gap",
            "2. Batch Processing & Market Trends",
            "3. Model Evaluation & Pipeline Logs",
        ],
    )

    st.sidebar.markdown("---")
    apply_pii = st.sidebar.checkbox("Enable GDPR PII Masking", value=True, help="Redacts emails, phone numbers, and profile URLs before NLP processing.")
    st.sidebar.info(f"**NLP Engine:**\n{analyzer.backend_status}")
    st.sidebar.success(f"**Dataset:**\n{dataset_label}")

    # =========================================================================
    # PAGE 1: RESUME PARSER & SKILL GAP ANALYSIS
    # =========================================================================
    if page == "1. Resume Parser & Skill Gap":
        st.title("NLP Resume Parsing & Skill Gap Analysis")
        st.write(
            "Upload a digital **PDF/TXT** resume or select a sample candidate to extract technical skills "
            "using PyTorch/HuggingFace NER and compute a personalized Skill Gap against target roles."
        )

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.subheader("1. Candidate Resume Input")
            input_mode = st.radio("Input Source", ["Sample Candidate", "Upload PDF / TXT"], horizontal=True)

            raw_text = ""
            if input_mode == "Upload PDF / TXT":
                uploaded = st.file_uploader("Upload Resume (.pdf or .txt)", type=["pdf", "txt"])
                if uploaded is not None:
                    try:
                        raw_text = extract_text_from_upload(uploaded)
                        st.success(f"Loaded `{uploaded.name}` ({len(raw_text)} characters)")
                    except Exception as e:
                        st.error(f"Error reading file: {e}")
            else:
                options = [f"{r['id']} — {r['role']}" for r in dataset[:25]]
                selected_idx = st.selectbox("Select Candidate:", range(len(options)), format_func=lambda i: options[i])
                raw_text = dataset[selected_idx]["text"]

            resume_text = st.text_area("Resume Text (editable):", value=raw_text, height=220)

        with col2:
            st.subheader("2. Target Job Profile")
            job_name = st.selectbox("Choose Target Role:", list(TARGET_JOBS.keys()))
            target_skills = st.multiselect(
                "Required Technical Skills (customizable):",
                options=sorted(SKILL_TAXONOMY.keys()),
                default=TARGET_JOBS[job_name],
            )

        st.markdown("---")
        if st.button("Run NLP Pipeline & Compute Skill Gap", type="primary"):
            if not resume_text.strip():
                st.warning("Please provide or upload resume text first.")
                return

            processed_text = resume_text
            pii_audit = {"total_pii_redacted": 0}
            if apply_pii:
                processed_text, pii_audit = mask_pii(resume_text)

            with st.spinner("Running PyTorch / HuggingFace NER & Skill Extraction..."):
                nlp_result = analyzer.extract_entities_and_skills(processed_text)
                gap_result = analyzer.calculate_gap(nlp_result["skills"], target_skills)

            if apply_pii and pii_audit["total_pii_redacted"] > 0:
                st.info(
                    f"**GDPR PII Redaction Applied:** Redacted {pii_audit['total_pii_redacted']} sensitive item(s) "
                    f"(Emails: {pii_audit['emails_redacted']}, Phones: {pii_audit['phones_redacted']}, URLs: {pii_audit['urls_redacted']})."
                )
                with st.expander("Preview Anonymized Resume Text"):
                    st.text(processed_text)

            # KPI Metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Match Score", f"{gap_result['match_score']}%")
            m2.metric("Matched Skills", f"{len(gap_result['matches'])} / {len(target_skills)}")
            m3.metric("Missing Skills (Gap)", len(gap_result["missing"]))
            m4.metric("Inference Latency", f"{nlp_result['latency_ms']} ms")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Matched Skills")
                if gap_result["matches"]:
                    for s in gap_result["matches"]:
                        st.markdown(f"- **{s}**")
                else:
                    st.write("No matching skills found.")

            with c2:
                st.markdown("#### Missing Skills (Skill Gap)")
                if gap_result["missing"]:
                    for s in gap_result["missing"]:
                        st.markdown(f"- {s}")
                else:
                    st.success("Full match — no missing skills!")

            if gap_result["additional_skills"]:
                st.markdown(f"**Additional Candidate Skills Detected:** {', '.join(gap_result['additional_skills'])}")

            # Show real HuggingFace BERT NER entities
            if nlp_result["ner_entities"]:
                with st.expander(f"Raw HuggingFace BERT NER Entities ({len(nlp_result['ner_entities'])} detected)"):
                    st.dataframe(pd.DataFrame(nlp_result["ner_entities"]), use_container_width=True)

            # Structured JSON Output (EDW / S3 Lakehouse payload)
            json_payload = {
                "target_role": job_name,
                "gdpr_pii_masked": apply_pii,
                "pii_redacted_count": pii_audit["total_pii_redacted"],
                "extracted_skills": nlp_result["skills"],
                "skill_gap_analysis": gap_result,
                "inference_latency_ms": nlp_result["latency_ms"],
            }
            st.download_button(
                label="Download Structured JSON Profile",
                data=json.dumps(json_payload, indent=2),
                file_name="skilltrend_candidate_profile.json",
                mime="application/json",
            )

    # =========================================================================
    # PAGE 2: BATCH PROCESSING & MARKET TRENDS
    # =========================================================================
    elif page == "2. Batch Processing & Market Trends":
        st.title("Batch Resume Processing & Skill Market Trends")
        st.write(
            "Simulates SkillTrend Analytics' batch ingestion pipeline (AWS S3 -> ECS/SageMaker -> Redshift EDW) "
            "to measure local throughput and aggregate skill demand across the resume corpus."
        )

        max_n = min(len(dataset), 220)
        batch_size = st.slider("Number of Resumes to Process in Batch:", min_value=5, max_value=max_n, value=min(15, max_n), step=5)
        run_bert = st.checkbox("Run full PyTorch BERT NER on every resume in batch (slower on CPU)", value=False)

        if st.button("Execute Batch Pipeline", type="primary"):
            with st.spinner(f"Processing {batch_size} resumes..."):
                eval_res = evaluate_batch(
                    analyzer=analyzer,
                    dataset=dataset,
                    limit=batch_size,
                    apply_pii_mask=apply_pii,
                    run_ner_in_batch=run_bert,
                )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Resumes Processed", batch_size)
            k2.metric("Total Time", f"{eval_res['total_time_sec']} s")
            k3.metric("Throughput", f"{eval_res['throughput_rps']} resumes/s")
            k4.metric("PII Items Redacted", eval_res["total_pii_redacted"])

            st.markdown("---")
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Top Technical Skills in Corpus")
                if not eval_res["top_skills_df"].empty:
                    st.bar_chart(eval_res["top_skills_df"].set_index("Skill"))
            with col_b:
                st.subheader("Skill Distribution by Domain")
                if not eval_res["category_df"].empty:
                    st.bar_chart(eval_res["category_df"].set_index("Category"))

            # Projected AWS Scaling Table
            rps = eval_res["throughput_rps"]
            scaling_df = pd.DataFrame([
                {"Deployment Tier": "Local Prototype (1 CPU)", "Throughput (resumes/sec)": rps, "Est. Daily Capacity": f"{int(rps * 86400):,}"},
                {"Deployment Tier": "AWS ECS Fargate (4 Workers)", "Throughput (resumes/sec)": round(rps * 4, 2), "Est. Daily Capacity": f"{int(rps * 4 * 86400):,}"},
                {"Deployment Tier": "AWS SageMaker Async (8 GPU/CPU Workers)", "Throughput (resumes/sec)": round(rps * 12, 2), "Est. Daily Capacity": f"{int(rps * 12 * 86400):,}"},
            ])
            st.subheader("Big Data Scaling Projection (Local vs. Target AWS Architecture)")
            st.dataframe(scaling_df, use_container_width=True)

    # =========================================================================
    # PAGE 3: MODEL EVALUATION & PIPELINE LOGS
    # =========================================================================
    elif page == "3. Model Evaluation & Pipeline Logs":
        st.title("NER Model Evaluation & Execution Logs")
        st.write(
            "Computes real **Precision, Recall, and F1-Score** against ground-truth skill annotations "
            "and displays live pipeline logs for auditability (GDPR & Data Provenance)."
        )

        eval_n = st.slider("Evaluation Sample Size:", min_value=5, max_value=min(len(dataset), 100), value=min(15, len(dataset)), step=5)
        if st.button("Run Ground-Truth Evaluation", type="primary"):
            with st.spinner("Evaluating extraction accuracy..."):
                eval_res = evaluate_batch(
                    analyzer=analyzer,
                    dataset=dataset,
                    limit=eval_n,
                    apply_pii_mask=apply_pii,
                    run_ner_in_batch=False,
                )

            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Micro Precision", f"{eval_res['micro_precision']:.3f}")
            e2.metric("Micro Recall", f"{eval_res['micro_recall']:.3f}")
            e3.metric("Micro F1-Score", f"{eval_res['micro_f1']:.3f}")
            e4.metric("Avg Latency", f"{round(eval_res['results_df']['Latency (ms)'].mean(), 2)} ms")

            st.subheader("Per-Resume Evaluation Results")
            st.dataframe(eval_res["results_df"], use_container_width=True)

            st.subheader("Precision / Recall / F1 Comparison Across Samples")
            chart_df = eval_res["results_df"].set_index("Resume ID")[["Precision", "Recall", "F1-Score"]]
            st.bar_chart(chart_df, stack=False)

        st.markdown("---")
        st.subheader("Pipeline Execution Logs (`logs/pipeline.log`)")
        log_path = os.path.join("logs", "pipeline.log")
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as lf:
                log_text = lf.read()
            st.code(log_text[-4000:] if len(log_text) > 4000 else log_text, language="log")
            st.download_button("Download Full Log File", data=log_text, file_name="skilltrend_pipeline.log", mime="text/plain")
        else:
            st.info("No logs recorded yet. Run the Resume Parser or Evaluation to generate logs.")


if __name__ == "__main__":
    main()

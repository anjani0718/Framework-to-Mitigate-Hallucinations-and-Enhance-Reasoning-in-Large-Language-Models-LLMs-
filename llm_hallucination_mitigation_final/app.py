import streamlit as st
import pandas as pd
from methods import self_consistency, rag_answer, chain_of_verification, ollama_available
from evaluation import evaluate_single_question, load_benchmark, evaluate_benchmark
from report import make_csv_report, make_pdf_report

st.set_page_config(page_title="LLM Hallucination Mitigation Framework", layout="wide")

st.title("LLM Hallucination Mitigation Framework")
st.caption("Self-Consistency • FAISS RAG • Chain-of-Verification • Benchmark Evaluation")

if not ollama_available():
    st.warning("Ollama is not running. Start Ollama and make sure llama3.2 is available.")
    st.code("ollama pull llama3.2\nstreamlit run app.py")

question = st.text_area("Enter your question", "What is the capital of Australia?")
techniques = st.multiselect(
    "Select techniques",
    ["Self-Consistency", "RAG", "CoVe"],
    default=["Self-Consistency", "RAG", "CoVe"]
)

if st.button("Run comparison", type="primary") and question.strip():
    results = {}
    with st.spinner("Running selected techniques..."):
        if "Self-Consistency" in techniques:
            results["Self-Consistency"] = self_consistency(question)
        if "RAG" in techniques:
            results["RAG"] = rag_answer(question)
        if "CoVe" in techniques:
            results["CoVe"] = chain_of_verification(question)

    st.subheader("Answers")
    rows = []
    for name, result in results.items():
        st.markdown(f"### {name}")
        st.write(result["answer"])
        if result.get("sources"):
            st.caption("Retrieved sources: " + " | ".join(result["sources"]))
        if result.get("verification"):
            with st.expander("Verification details"):
                st.write(result["verification"])
        if result.get("candidates"):
            with st.expander("Self-Consistency candidates"):
                for i, a in enumerate(result["candidates"], 1):
                    st.write(f"{i}. {a}")
        rows.append({"Technique": name, "Answer": result["answer"]})

    if rows:
        st.subheader("Comparison")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.download_button(
            "Download question results CSV",
            data=make_csv_report(rows),
            file_name="question_comparison.csv",
            mime="text/csv"
        )

st.divider()
st.header("Benchmark Evaluation")

col1, col2 = st.columns(2)
with col1:
    benchmark = st.selectbox("Dataset", ["TruthfulQA", "HotpotQA"])
with col2:
    limit = st.number_input("Questions to evaluate", min_value=1, max_value=50, value=5)

st.info("Benchmark runs call your local Ollama model. Start with 5 questions for testing.")

if st.button("Load benchmark"):
    try:
        data = load_benchmark(benchmark, int(limit))
        st.session_state["benchmark_data"] = data
        st.success(f"Loaded {len(data)} questions.")
        st.dataframe(pd.DataFrame(data).head(10), use_container_width=True)
    except Exception as e:
        st.error(f"Could not load dataset: {e}")

if st.button("Run benchmark evaluation") and "benchmark_data" in st.session_state:
    with st.spinner("Evaluating techniques. This may take some time..."):
        summary, detail = evaluate_benchmark(
            benchmark, st.session_state["benchmark_data"],
            techniques=["Self-Consistency", "RAG", "CoVe"]
        )
    st.session_state["summary"] = summary
    st.session_state["detail"] = detail

if "summary" in st.session_state:
    st.subheader("Evaluation Metrics")
    summary_df = pd.DataFrame(st.session_state["summary"])
    st.dataframe(summary_df, use_container_width=True)

    st.subheader("Metric Comparison")
    chart_df = summary_df.set_index("Technique")[["Accuracy (%)", "Hallucination Rate (%)", "Reasoning Quality (%)"]]
    st.bar_chart(chart_df)

    csv_bytes = make_csv_report(st.session_state["detail"])
    pdf_bytes = make_pdf_report(summary_df, st.session_state["detail"])

    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Download CSV report", csv_bytes, "evaluation_report.csv", "text/csv")
    with c2:
        st.download_button("Download PDF report", pdf_bytes, "evaluation_report.pdf", "application/pdf")

st.divider()
st.markdown("""
### Project Architecture
**User Question → Self-Consistency / FAISS RAG / CoVe → Evaluation → Accuracy / Hallucination Rate / Reasoning Quality → Comparison Report**

**Local model:** Ollama + Llama 3.2. No OpenAI API key is required.
""")

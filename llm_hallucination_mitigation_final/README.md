# LLM Hallucination Mitigation Framework

## Project
Framework to Mitigate Hallucination and Enhance Reasoning in LLMs.

## Techniques
1. Self-Consistency
2. Retrieval-Augmented Generation (RAG) using FAISS + Sentence Transformers
3. Chain-of-Verification (CoVe)

## Evaluation
- TruthfulQA
- HotpotQA
- Accuracy
- Hallucination Rate
- Reasoning Quality
- Comparison charts
- CSV and PDF reports

## Local model
This project uses Ollama + Llama 3.2. No OpenAI API key is required.

## Installation

Install Ollama and pull the model:

```text
ollama pull llama3.2
```

Create a Python virtual environment if desired, then:

```text
pip install -r requirements.txt
```

Run:

```text
streamlit run app.py
```

Open the Streamlit URL shown in the terminal.

## Benchmark notes

The first benchmark download requires an internet connection because the datasets are loaded through the Hugging Face `datasets` library.

Start with 5 questions while testing. Larger runs can take a long time because each technique calls the local LLM multiple times.

## Important evaluation note

For this student prototype, hallucination rate is defined as:

`100 - benchmark accuracy`

Reasoning quality is a transparent heuristic. For a research-grade final report, add human evaluation or a validated automated judge and clearly document the methodology.

## Project structure

- app.py - Streamlit dashboard
- methods.py - Self-Consistency, RAG, CoVe
- rag_store.py - FAISS + Sentence Transformer retrieval
- evaluation.py - TruthfulQA/HotpotQA loading and metrics
- report.py - CSV/PDF report generation
- run_eval.py - command-line benchmark runner
- data/knowledge_base.txt - local RAG knowledge base
- requirements.txt - dependencies

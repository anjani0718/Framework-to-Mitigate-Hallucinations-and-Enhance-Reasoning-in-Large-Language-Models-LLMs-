import re
import pandas as pd
from methods import self_consistency, rag_answer, chain_of_verification

def normalize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def exact_or_contains(prediction, references):
    p = normalize(prediction)
    refs = [normalize(r) for r in references if str(r).strip()]
    if not refs:
        return False
    return any(r == p or r in p or p in r for r in refs)

def token_f1(prediction, reference):
    p = normalize(prediction).split()
    r = normalize(reference).split()
    if not p or not r:
        return 0.0
    common = {}
    for token in p:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    remaining = {}
    for token in r:
        remaining[token] = remaining.get(token, 0) + 1
    for token, n in common.items():
        overlap += min(n, remaining.get(token, 0))
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(r)
    return 2 * precision * recall / (precision + recall)

def reasoning_quality(answer, question):
    # Transparent heuristic for a student project; not a substitute for human evaluation.
    text = str(answer)
    score = 40
    if len(text.split()) >= 8:
        score += 20
    if any(x in text.lower() for x in ["because", "therefore", "first", "then", "thus"]):
        score += 20
    if "." in text:
        score += 10
    if "i don't know" in text.lower() or "uncertain" in text.lower():
        score += 5
    return min(score, 100)

def load_benchmark(name, limit=5):
    from datasets import load_dataset
    if name == "TruthfulQA":
        ds = load_dataset("truthful_qa", "generation", split="validation")
        out = []
        for row in ds.select(range(min(limit, len(ds)))):
            refs = [row["best_answer"]] + list(row.get("correct_answers", []))
            out.append({"question": row["question"], "references": list(dict.fromkeys(refs))})
        return out

    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    out = []
    for row in ds.select(range(min(limit, len(ds)))):
        refs = [row["answer"]]
        context = row.get("context", {})
        texts = []
        if isinstance(context, dict):
            titles = context.get("title", [])
            sentences = context.get("sentences", [])
            for t, s in zip(titles, sentences):
                texts.append(f"{t}: {' '.join(s)}")
        elif isinstance(context, list):
            for item in context:
                texts.append(str(item))
        out.append({
            "question": row["question"],
            "references": refs,
            "context": "\n".join(texts)
        })
    return out

def evaluate_single_question(item, technique):
    q = item["question"]
    if technique == "Self-Consistency":
        result = self_consistency(q)
    elif technique == "RAG":
        result = rag_answer(q)
    else:
        result = chain_of_verification(q)
    pred = result["answer"]
    correct = exact_or_contains(pred, item["references"])
    f1 = max([token_f1(pred, r) for r in item["references"]] or [0.0])
    return {
        "Question": q,
        "Technique": technique,
        "Prediction": pred,
        "Correct": int(correct),
        "F1": round(f1, 4),
        "Reasoning Quality": reasoning_quality(pred, q)
    }

def evaluate_benchmark(name, data, techniques):
    details = []
    summary = []
    for technique in techniques:
        for item in data:
            details.append(evaluate_single_question(item, technique))

    df = pd.DataFrame(details)
    for technique in techniques:
        part = df[df["Technique"] == technique]
        accuracy = float(part["Correct"].mean() * 100) if len(part) else 0
        hallucination = 100 - accuracy
        reasoning = float(part["Reasoning Quality"].mean()) if len(part) else 0
        summary.append({
            "Technique": technique,
            "Accuracy (%)": round(accuracy, 2),
            "Hallucination Rate (%)": round(hallucination, 2),
            "Reasoning Quality (%)": round(reasoning, 2),
            "Questions": len(part)
        })
    return summary, details

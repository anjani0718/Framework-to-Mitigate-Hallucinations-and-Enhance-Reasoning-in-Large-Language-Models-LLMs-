import json
import re
import urllib.request
import urllib.error
from rag_store import retrieve_context

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"

def ollama_available():
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False

def local_llm(prompt, temperature=0.2):
    payload = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature}
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8"))
            return data.get("response", "").strip()
    except Exception as e:
        return f"[LOCAL MODEL ERROR] {e}"

def clean_answer(text):
    text = re.sub(r"(?i)^(final answer|answer)\s*:\s*", "", text.strip())
    return text.strip()

def self_consistency(question, samples=5):
    candidates = []
    for _ in range(samples):
        prompt = f"""Answer the question accurately.
Give only the answer and a short explanation.
Question: {question}"""
        candidates.append(clean_answer(local_llm(prompt, temperature=0.7)))

    normalized = [re.sub(r"\W+", " ", x.lower()).strip() for x in candidates]
    counts = {}
    for x in normalized:
        counts[x] = counts.get(x, 0) + 1
    best_norm = max(counts, key=counts.get)
    best_index = normalized.index(best_norm)
    return {
        "answer": candidates[best_index],
        "candidates": candidates,
        "verification": f"Selected the most frequent normalized response ({counts[best_norm]}/{len(candidates)} votes).",
        "sources": []
    }

def rag_answer(question):
    docs = retrieve_context(question, top_k=4)
    context = "\n\n".join([d["text"] for d in docs])
    prompt = f"""Answer the question using ONLY the retrieved context below.
If the context does not contain enough information, say that the evidence is insufficient.
Question: {question}

Retrieved context:
{context}

Give a concise answer and cite the relevant context by mentioning its source title."""
    answer = clean_answer(local_llm(prompt, temperature=0.1))
    return {
        "answer": answer,
        "sources": [d["title"] for d in docs],
        "verification": "Answer generated from FAISS-retrieved context.",
        "candidates": []
    }

def chain_of_verification(question):
    draft = clean_answer(local_llm(
        f"Answer this question carefully. Produce a draft answer with factual claims.\nQuestion: {question}",
        temperature=0.2
    ))
    verification_questions = local_llm(
        f"""Create exactly 3 short verification questions that can test the factual claims in this draft.
Original question: {question}
Draft answer: {draft}
Return only the 3 questions, numbered 1 to 3."""
    )
    final = clean_answer(local_llm(
        f"""Verify and correct the draft using the verification questions.
Original question: {question}
Draft:
{draft}

Verification questions:
{verification_questions}

Return the corrected final answer. Do not invent facts. If a claim cannot be verified from your knowledge, state uncertainty.""",
        temperature=0.1
    ))
    return {
        "answer": final,
        "verification": f"Draft:\n{draft}\n\nVerification questions:\n{verification_questions}",
        "sources": [],
        "candidates": []
    }

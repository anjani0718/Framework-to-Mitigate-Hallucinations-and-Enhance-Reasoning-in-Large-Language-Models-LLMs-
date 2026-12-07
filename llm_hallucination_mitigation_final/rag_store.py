from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
DOC_FILE = DATA_DIR / "knowledge_base.txt"

_index = None
_model = None
_documents = None

def _load_documents():
    global _documents
    if _documents is not None:
        return _documents
    text = DOC_FILE.read_text(encoding="utf-8")
    blocks = [b.strip() for b in text.split("\n---\n") if b.strip()]
    docs = []
    for i, block in enumerate(blocks):
        lines = block.splitlines()
        title = lines[0].replace("TITLE:", "").strip() if lines else f"Document {i+1}"
        body = "\n".join(lines[1:]).strip()
        docs.append({"title": title, "text": body})
    _documents = docs
    return docs

def _build_index():
    global _index, _model
    if _index is not None:
        return
    from sentence_transformers import SentenceTransformer
    import faiss
    docs = _load_documents()
    _model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = _model.encode([d["text"] for d in docs], normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")
    _index = faiss.IndexFlatIP(embeddings.shape[1])
    _index.add(embeddings)

def retrieve_context(query, top_k=4):
    try:
        _build_index()
        import numpy as np
        q = _model.encode([query], normalize_embeddings=True)
        q = np.asarray(q, dtype="float32")
        scores, ids = _index.search(q, min(top_k, len(_load_documents())))
        docs = _load_documents()
        return [docs[i] for i in ids[0] if i >= 0]
    except Exception:
        # Lightweight fallback so the application can still run before FAISS is installed.
        words = set(query.lower().split())
        scored = []
        for d in _load_documents():
            score = len(words.intersection(set(d["text"].lower().split())))
            scored.append((score, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_k]]

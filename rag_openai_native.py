# Step 1: Setting up and Document Preparation
## Setting up environment and preparing documents for RAG.

### Loading the Environment and Initializing the RAG Model
import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load API key from .env
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY not found in .env")

client = OpenAI()

# 2. Load and chunk source.txt
with open("source.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    cleaned = " ".join(text.split())
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        chunk = cleaned[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


chunks = chunk_text(raw_text)
print(f"Step 1 OK! Total chunks: {len(chunks)}")
if chunks:
    print("Chunk 0:", chunks[0])

# Step 2: Generate Embeddings

import numpy as np


def get_embeddings(texts: list[str], model: str = "text-embedding-3-small") -> np.ndarray:
    if not texts:
        return np.empty((0, 1536), dtype=np.float32)

    response = client.embeddings.create(
        model=model,
        input=texts,
    )
    # Preserve exact input order using item.index
    sorted_items = sorted(response.data, key=lambda item: item.index)
    vectors = [item.embedding for item in sorted_items]
    return np.array(vectors, dtype=np.float32)


chunk_embeddings = get_embeddings(chunks, model="text-embedding-3-small")
print(f"Step 2 OK! Embeddings shape: {chunk_embeddings.shape}")

# Step 3: Implement Vector Search

def cosine_similarity_matrix(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec)
    doc_norms = np.linalg.norm(doc_vecs, axis=1)
    if query_norm == 0 or np.any(doc_norms == 0):
        return np.zeros(len(doc_vecs), dtype=np.float32)
    return (doc_vecs @ query_vec) / (doc_norms * query_norm)


def retrieve_top_k(
    query: str,
    chunk_embeddings: np.ndarray,
    chunks: list[str],
    k: int = 2,
    model: str = "text-embedding-3-small",
) -> list[tuple[float, str]]:
    if len(chunks) == 0 or len(chunk_embeddings) == 0:
        return []
    query_emb = get_embeddings([query], model=model)[0]
    scores = cosine_similarity_matrix(query_emb, chunk_embeddings)
    top_indices = np.argsort(scores)[::-1][: min(k, len(chunks))]
    return [(float(scores[idx]), chunks[idx]) for idx in top_indices]


sample_question = "What are the three components of Trustworthy AI and how do they relate to each other?"
top_matches = retrieve_top_k(sample_question, chunk_embeddings, chunks, k=3)

print("Step 3 OK! Top retrieved chunks:")
for score, chunk in top_matches:
    print(f"  [score={score:.4f}] {chunk}")


# Step 4: Build the RAG Query Function (rag_query)

def rag_query(
    question: str,
    chunk_embeddings: np.ndarray,
    chunks: list[str],
    k: int = 3,
    embedding_model: str = "text-embedding-3-small",
    chat_model: str = "gpt-4o-mini",
) -> tuple[str, list[tuple[float, str]]]:
    matches = retrieve_top_k(
        query=question,
        chunk_embeddings=chunk_embeddings,
        chunks=chunks,
        k=k,
        model=embedding_model,
    )
    context = "\n\n---\n\n".join(
        f"[Chunk {idx + 1} | score={score:.4f}]\n{chunk}"
        for idx, (score, chunk) in enumerate(matches)
    )

    prompt = f"""Answer the question using ONLY the context below.
If the answer cannot be found in the context, reply exactly: "I don't know."
Do not bring in outside knowledge or make assumptions beyond the context.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content or ""
    return answer, matches


test_questions = [
    "What are the three components of Trustworthy AI and how do they relate to each other?",
    "What are the four ethical principles in Chapter I?",
    "What does the document say about the EU AI Act penalty fines?",
]

for q in test_questions:
    ans, retrieved = rag_query(q, chunk_embeddings, chunks, k=3)
    print("=" * 60)
    print("QUESTION:", q)
    print("RETRIEVED CHUNKS:", len(retrieved))
    for score, ch in retrieved:
        print(f"  - score={score:.4f}: {ch[:140]}...")
    print("ANSWER:\n", ans)



# optional Extensions Activities:

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY not found in .env")

client = OpenAI()
CACHE_DIR = Path(".rag_cache")


# ==========================================
# STEP 1: LOAD & CHUNK + EXTENSION 4 (CACHE)
# ==========================================
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        part = cleaned[start : start + chunk_size].strip()
        if part:
            chunks.append(part)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def file_fingerprint(path: Path, chunk_size: int, overlap: int, model: str) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    h.update(f"|{chunk_size}|{overlap}|{model}".encode("utf-8"))
    return h.hexdigest()[:16]


def get_cached_chunks_and_embeddings(
    source_path: str = "source.txt",
    chunk_size: int = 400,
    overlap: int = 80,
    embedding_model: str = "text-embedding-3-small",
    batch_size: int = 64,
) -> tuple[list[str], np.ndarray, bool]:
    path = Path(source_path)
    raw_text = path.read_text(encoding="utf-8")
    chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)

    CACHE_DIR.mkdir(exist_ok=True)
    fp = file_fingerprint(path, chunk_size, overlap, embedding_model)
    cache_file = CACHE_DIR / f"cache_{fp}.npz"
    meta_file = CACHE_DIR / f"meta_{fp}.json"

    if cache_file.exists() and meta_file.exists():
        data = np.load(cache_file)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return meta["chunks"], data["embeddings"], True

    # Batch embedding generation (Extension 4: batch processing)
    all_vectors: list[list[float]] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        resp = client.embeddings.create(model=embedding_model, input=batch)
        ordered = sorted(resp.data, key=lambda item: item.index)
        all_vectors.extend(item.embedding for item in ordered)

    embeddings = np.array(all_vectors, dtype=np.float32)
    np.savez_compressed(cache_file, embeddings=embeddings)
    meta_file.write_text(json.dumps({"chunks": chunks}, ensure_ascii=False), encoding="utf-8")
    return chunks, embeddings, False


# ==========================================
# EXTENSION 2: HYBRID SEARCH (VECTOR + BM25)
# ==========================================
STOPWORDS = {
    "the", "and", "or", "to", "of", "in", "a", "an", "is", "are", "for",
    "on", "with", "that", "this", "it", "as", "by", "from", "be", "at",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def bm25_scores(query: str, chunks: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    q_tokens = tokenize(query)
    if not chunks or not q_tokens:
        return np.zeros(len(chunks), dtype=np.float32)

    doc_token_lists = [tokenize(c) for c in chunks]
    doc_lens = [len(dt) for dt in doc_token_lists]
    avgdl = sum(doc_lens) / max(len(doc_lens), 1)
    n_docs = len(chunks)

    df = Counter()
    doc_freqs = []
    for dt in doc_token_lists:
        freqs = Counter(dt)
        doc_freqs.append(freqs)
        for term in freqs:
            df[term] += 1

    scores = np.zeros(n_docs, dtype=np.float32)
    for idx, freqs in enumerate(doc_freqs):
        dl = doc_lens[idx]
        score = 0.0
        for term in q_tokens:
            if term not in freqs:
                continue
            tf = freqs[term]
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1 - b + b * (dl / max(avgdl, 1e-9)))
            score += idf * ((tf * (k1 + 1)) / denom)
        scores[idx] = score
    return scores


def cosine_scores(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    q_norm = np.linalg.norm(query_vec)
    d_norms = np.linalg.norm(doc_vecs, axis=1)
    if q_norm == 0 or np.any(d_norms == 0):
        return np.zeros(len(doc_vecs), dtype=np.float32)
    return (doc_vecs @ query_vec) / (d_norms * q_norm)


def hybrid_retrieve(
    query: str,
    chunks: list[str],
    chunk_embeddings: np.ndarray,
    top_n: int = 8,
    alpha: float = 0.65,
    embedding_model: str = "text-embedding-3-small",
) -> list[dict]:
    q_emb = np.array(
        client.embeddings.create(model=embedding_model, input=[query]).data[0].embedding,
        dtype=np.float32,
    )
    vec_s = cosine_scores(q_emb, chunk_embeddings)
    lex_s = bm25_scores(query, chunks)

    # Normalize each signal to [0, 1] before blending
    vec_norm = (vec_s - vec_s.min()) / (vec_s.max() - vec_s.min() + 1e-9)
    lex_norm = (lex_s - lex_s.min()) / (lex_s.max() - lex_s.min() + 1e-9)
    combined = alpha * vec_norm + (1.0 - alpha) * lex_norm

    top_idx = np.argsort(combined)[::-1][: min(top_n, len(chunks))]
    return [
        {
            "index": int(i),
            "chunk": chunks[int(i)],
            "hybrid_score": float(combined[int(i)]),
            "vec_score": float(vec_s[int(i)]),
            "bm25_score": float(lex_s[int(i)]),
        }
        for i in top_idx
    ]


# ==========================================
# EXTENSION 1: RERANKING
# ==========================================
def rerank_candidates(query: str, candidates: list[dict], top_k: int = 3) -> list[dict]:
    """
    Scores candidate chunks by query-term coverage + density.
    Swap in Cohere Rerank API here if you have a COHERE_API_KEY configured.
    """
    q_terms = set(tokenize(query))
    if not q_terms:
        return candidates[:top_k]

    rescored = []
    for item in candidates:
        c_tokens = tokenize(item["chunk"])
        c_set = set(c_tokens)
        overlap = len(q_terms & c_set) / len(q_terms)
        density = sum(1 for t in c_tokens if t in q_terms) / max(len(c_tokens), 1)
        rerank_score = 0.6 * item["hybrid_score"] + 0.25 * overlap + 0.15 * density
        enriched = {**item, "rerank_score": float(rerank_score)}
        rescored.append(enriched)

    rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return rescored[:top_k]


# ==========================================
# EXTENSION 3: CONVERSATION MEMORY
# ==========================================
def contextualize_question(
    question: str,
    history: list[tuple[str, str]],
    chat_model: str = "gpt-4o-mini",
) -> str:
    if not history:
        return question

    formatted_history = "\n".join(
        f"User: {u}\nAssistant: {a}" for u, a in history[-3:]
    )
    prompt = f"""Rewrite the latest user question so it is self-contained using the chat history.
Do not answer the question. Return ONLY the rewritten question.

Chat History:
{formatted_history}

Latest Question:
{question}

Standalone Question:"""

    resp = client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    rewritten = (resp.choices[0].message.content or "").strip()
    return rewritten or question


# ==========================================
# EXTENSION 4 (TOKEN BUDGET) + STEP 4 QUERY
# ==========================================
def build_budgeted_context(evidence: list[dict], max_chars: int = 2400) -> str:
    parts = []
    used = 0
    for rank, item in enumerate(evidence, start=1):
        block = f"[Source {rank} | rerank={item['rerank_score']:.3f}]\n{item['chunk']}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block) + 6
    return "\n\n---\n\n".join(parts)


def ask_rag(
    question: str,
    chunks: list[str],
    chunk_embeddings: np.ndarray,
    history: list[tuple[str, str]] | None = None,
    top_k: int = 3,
    chat_model: str = "gpt-4o-mini",
) -> dict:
    history = history or []
    standalone_q = contextualize_question(question, history=history, chat_model=chat_model)
    candidates = hybrid_retrieve(standalone_q, chunks, chunk_embeddings, top_n=8)
    selected = rerank_candidates(standalone_q, candidates, top_k=top_k)
    context = build_budgeted_context(selected, max_chars=2400)

    prompt = f"""Answer ONLY using the provided context.
If the context does not contain the answer, reply with exact text: I don't know.
Do not guess or use outside facts.

Context:
{context}

Question:
{standalone_q}
"""

    resp = client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = (resp.choices[0].message.content or "").strip()
    history.append((question, answer))
    return {
        "original_question": question,
        "standalone_question": standalone_q,
        "answer": answer,
        "evidence": selected,
    }


# ==========================================
# EXTENSION 5: EVALUATION METRICS
# ==========================================
def evaluate_pipeline(chunks: list[str], chunk_embeddings: np.ndarray) -> dict:
    eval_suite = [
        {
            "q": "What are the three components of Trustworthy AI?",
            "expected_terms": ["lawful", "ethical", "robust"],
            "answerable": True,
        },
        {
            "q": "What are the four ethical principles in Chapter I?",
            "expected_terms": ["autonomy", "harm", "fairness", "explicability"],
            "answerable": True,
        },
        {
            "q": "What does the document say about EU AI Act penalty fines?",
            "expected_terms": [],
            "answerable": False,
        },
    ]

    hits = 0
    abstention_correct = 0
    answerable_total = sum(1 for item in eval_suite if item["answerable"])
    unanswerable_total = sum(1 for item in eval_suite if not item["answerable"])

    for case in eval_suite:
        out = ask_rag(case["q"], chunks, chunk_embeddings, history=[], top_k=4)
        combined_ev = " ".join(e["chunk"].lower() for e in out["evidence"])
        ans_lower = out["answer"].lower()

        if case["answerable"]:
            if any(term in combined_ev for term in case["expected_terms"]):
                hits += 1
        else:
            if "i don't know" in ans_lower:
                abstention_correct += 1

    return {
        "retrieval_hit_rate": f"{hits}/{answerable_total}",
        "abstention_accuracy": f"{abstention_correct}/{unanswerable_total}",
    }


if __name__ == "__main__":
    chunks, embeddings, cache_hit = get_cached_chunks_and_embeddings("source.txt")
    print(f"Chunks: {len(chunks)} | Embeddings: {embeddings.shape} | Cache hit: {cache_hit}")

    chat_history: list[tuple[str, str]] = []
    r1 = ask_rag(
        "What are the four ethical principles in Chapter I?",
        chunks,
        embeddings,
        history=chat_history,
        top_k=4,
    )
    print("\n--- Turn 1 ---")
    print("Q:", r1["original_question"])
    print("A:", r1["answer"])

    r2 = ask_rag(
        "Why do tensions arise between them?",
        chunks,
        embeddings,
        history=chat_history,
        top_k=4,
    )
    print("\n--- Turn 2 (Memory Test) ---")
    print("Q:", r2["original_question"], "-> Rewritten:", r2["standalone_question"])
    print("A:", r2["answer"])

    metrics = evaluate_pipeline(chunks, embeddings)
    print("\n--- Eval Metrics ---")
    print(metrics)


# Targeted Improvement: Trace View + Better Chunking (Boundary-Aware Chunking)

import re


def sentence_aware_chunks(
    text: str, max_chars: int = 550, overlap_sentences: int = 1
) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent) + (1 if current else 0)
        if current and current_len + sent_len > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current_len = sum(len(s) for s in current) + max(len(current) - 1, 0)
        current.append(sent)
        current_len += len(sent) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


def print_trace(result: dict) -> None:
    print("\n=== TRACE VIEW ===")
    print(f"Original Query   : {result['original_question']}")
    print(f"Standalone Query : {result['standalone_question']}")
    print(f"Retrieved Sources: {len(result['evidence'])}")
    for i, item in enumerate(result["evidence"], start=1):
        r_score = item.get("rerank_score", item.get("hybrid_score", 0.0))
        preview = item["chunk"][:180].replace("\n", " ")
        print(
            f"  [{i}] chunk_idx={item['index']} | rerank={r_score:.4f} "
            f"| vec={item['vec_score']:.4f} | bm25={item['bm25_score']:.4f}"
        )
        print(f"      text: {preview}...")
    print(f"Final Answer     : {result['answer']}")
    print("==================")
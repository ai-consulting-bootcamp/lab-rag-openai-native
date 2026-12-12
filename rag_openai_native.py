"""RAG with OpenAI (native): OpenAI API + NumPy only, no framework or vector database.

Source: the 15 slides of the Trustworthy AI PDF (text extracted in the chunking lab).
Run from this folder with: python rag_openai_native.py
"""

import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# --- Step 1: setup and document preparation ---

# Read OPENAI_API_KEY from .env so the key never appears in the code.
load_dotenv()
client = OpenAI()

# Build paths from this file's location so the script works from any folder.
DATA = Path(__file__).parent / "data"

# One chunk per slide: every slide is under 1,000 characters, so none needs splitting.
# The "id" label (slide-1 ... slide-15) is the source tracking used for citations.
slides = json.loads((DATA / "pdf_pages.json").read_text(encoding="utf-8"))

chunks = []
for number, text in enumerate(slides, start=1):
    chunks.append({"id": f"slide-{number}", "text": text})

# --- Step 2: generate embeddings ---

EMBED_MODEL = "text-embedding-3-small"
EMB_FILE = DATA / "chunks_with_embeddings.json"


def get_embeddings(texts):
    """Embed a list of texts in one batched API call; returns one vector per text, same order."""
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


# Vector storage: embeddings are saved next to their id and text in a JSON file.
# Later runs load the file instead of paying for the API again.
# Delete the file if the chunks change, or stale embeddings will be loaded.
if EMB_FILE.exists():
    chunks = json.loads(EMB_FILE.read_text(encoding="utf-8"))
else:
    vectors = get_embeddings([chunk["text"] for chunk in chunks])
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector
    EMB_FILE.write_text(json.dumps(chunks), encoding="utf-8")

print(len(chunks), "chunks embedded,", len(chunks[0]["embedding"]), "numbers each")

# --- Step 3: vector search ---


def cosine_similarity(a, b):
    """Similarity of two vectors: close to 1 = similar meaning, close to 0 = unrelated."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve_top_k(question, chunks, k=3):
    """Return the k chunks most similar to the question, each with its id and score.

    Unlike the lab template, this keeps the id and score with each chunk,
    so the evidence behind an answer can be printed and saved.
    """
    # The question must be embedded with the same model as the chunks.
    query_vector = get_embeddings([question])[0]
    results = []
    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["embedding"])
        results.append({"id": chunk["id"], "score": float(score), "text": chunk["text"]})
    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:k]


# --- Step 4: RAG query function ---

CHAT_MODEL = "gpt-4o-mini"
OUTPUTS = Path(__file__).parent / "outputs"


def rag_query(question, chunks, k=3):
    """Retrieve the top-k chunks, answer from them only, and return question, evidence and answer."""
    retrieved = retrieve_top_k(question, chunks, k=k)
    # Prefix each chunk with its slide label so the model can cite it.
    context = "\n\n".join(f'[{result["id"]}]\n{result["text"]}' for result in retrieved)
    # The lab's prompt, plus one line asking for a slide citation after each claim.
    prompt = f"""Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know."
After each claim, name the slide it comes from, for example [slide-2].

Context:
{context}

Question: {question}
Answer:"""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,  # most likely wording each time, so reruns are reproducible
    )
    answer = response.choices[0].message.content
    return {"question": question, "retrieved": retrieved, "answer": answer}


# --- Test runs ---
# 1: same wording as slide-2 / 2: paraphrase of slide-6 / 3: not in the slides
# 4: answer spread over slides 5 to 9, more than k=3 (the failure case in lab_proof.md)
questions = [
    "What are the three components of trustworthy AI?",
    "What should happen if an AI system stops working properly?",
    "What fines does the EU AI Act set for companies that break the rules?",
    "What are the 7 requirements for trustworthy AI and what does each one involve?",
]

runs = []
for question in questions:
    run = rag_query(question, chunks)
    runs.append(run)
    print("QUESTION:", run["question"])
    for result in run["retrieved"]:
        print(f'  {result["id"]}  score {result["score"]:.3f}')
    print("ANSWER:", run["answer"])
    print()

# Save every run (question, retrieved chunks with scores and text, answer) as evidence.
(OUTPUTS / "runs.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saved to outputs/runs.json")

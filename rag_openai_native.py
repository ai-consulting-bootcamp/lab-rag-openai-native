"""Document preparation for the OpenAI-native RAG lab.

This script loads the source PDF, creates inspectable chunks, and generates
OpenAI embeddings for those chunks.
"""

import json
from pathlib import Path

from dotenv import load_dotenv
import numpy as np
from openai import OpenAI
from pypdf import PdfReader


PDF_PATH = Path(__file__).parent / "data" / (
    "ai_hleg_ethics_guidelines_for_trustworthy_ai-en_"
    "87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf"
)
EMBEDDINGS_PATH = Path(__file__).parent / "data" / "chunk_embeddings.json"
EMBEDDING_MODEL = "text-embedding-3-small"


def chunk_words(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Split text into overlapping word-based chunks."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk:
            chunks.append(chunk)

    return chunks


def load_and_chunk_pdf(pdf_path: Path) -> list[dict]:
    """Extract each PDF page and return chunks with source metadata."""
    reader = PdfReader(str(pdf_path))
    all_chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        for chunk_number, text in enumerate(chunk_words(page_text), start=1):
            all_chunks.append(
                {
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_number,
                    "chunk": chunk_number,
                }
            )

    return all_chunks


def generate_embeddings(chunks: list[dict], model: str = EMBEDDING_MODEL) -> list[dict]:
    """Generate one embedding per chunk and retain its source metadata."""
    load_dotenv()
    client = OpenAI()
    texts = [chunk["text"] for chunk in chunks]
    response = client.embeddings.create(input=texts, model=model)

    embedded_chunks = []
    for chunk, embedding in zip(chunks, response.data):
        embedded_chunks.append({**chunk, "embedding": embedding.embedding})

    return embedded_chunks


def save_embeddings(embedded_chunks: list[dict], output_path: Path) -> None:
    """Save chunks and embeddings as JSON for the vector-search step."""
    output_path.write_text(
        json.dumps(embedded_chunks), encoding="utf-8"
    )


def load_embeddings(input_path: Path) -> list[dict]:
    """Load previously generated chunks and embeddings from JSON."""
    return json.loads(input_path.read_text(encoding="utf-8"))


def retrieve_top_k(
    question: str,
    embedded_chunks: list[dict],
    k: int = 3,
    model: str = EMBEDDING_MODEL,
) -> list[dict]:
    """Return the k most similar chunks for a question."""
    load_dotenv()
    client = OpenAI()
    query_response = client.embeddings.create(input=[question], model=model)
    query_vector = np.array(query_response.data[0].embedding)

    chunk_vectors = np.array([chunk["embedding"] for chunk in embedded_chunks])
    query_norm = np.linalg.norm(query_vector)
    chunk_norms = np.linalg.norm(chunk_vectors, axis=1)
    similarities = (chunk_vectors @ query_vector) / (chunk_norms * query_norm)

    ranked_indices = np.argsort(similarities)[::-1][:k]
    results = []
    for index in ranked_indices:
        result = dict(embedded_chunks[index])
        result["similarity"] = float(similarities[index])
        results.append(result)

    return results


def rag_query(
    question: str,
    embedded_chunks: list[dict],
    k: int = 3,
    model: str = "gpt-4o-mini",
) -> tuple[str, list[dict]]:
    """Answer a question using only the retrieved source context."""
    load_dotenv()
    client = OpenAI()
    top_chunks = retrieve_top_k(question, embedded_chunks, k=k)

    context_parts = []
    for result in top_chunks:
        context_parts.append(
            f"[Source: {result['source']}, page {result['page']}]\n"
            f"{result['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""Use only the context below to answer the question.
If the answer is not supported by the context, say \"I don't know.\"
Cite the relevant page number(s) in your answer.

Context:
{context}

Question: {question}
Answer:"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Answer only from the supplied context.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    answer = response.choices[0].message.content or "I don't know."
    return answer, top_chunks


if __name__ == "__main__":
    if EMBEDDINGS_PATH.exists():
        embedded_chunks = load_embeddings(EMBEDDINGS_PATH)
        chunks = [{key: value for key, value in chunk.items() if key != "embedding"}
                  for chunk in embedded_chunks]
        print(f"Loaded embeddings from: {EMBEDDINGS_PATH}")
    else:
        chunks = load_and_chunk_pdf(PDF_PATH)

    print(f"Source: {PDF_PATH.name}")
    print(f"Pages: {len(PdfReader(str(PDF_PATH)).pages)}")
    print(f"Chunks: {len(chunks)}")

    if chunks:
        first = chunks[0]
        print(f"First chunk: page {first['page']}, {len(first['text'].split())} words")
        print(first["text"][:500])

    if not EMBEDDINGS_PATH.exists():
        embedded_chunks = generate_embeddings(chunks)
        save_embeddings(embedded_chunks, EMBEDDINGS_PATH)
    dimensions = len(embedded_chunks[0]["embedding"]) if embedded_chunks else 0
    print(f"Embeddings: {len(embedded_chunks)} vectors, {dimensions} dimensions")
    print(f"Saved to: {EMBEDDINGS_PATH}")

    question = "What makes an AI system trustworthy?"
    results = retrieve_top_k(question, embedded_chunks, k=3)
    print(f"\nQuery: {question}")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. page {result['page']}, "
            f"similarity {result['similarity']:.4f}"
        )
        print(result["text"][:300].replace("\n", " "))

    answer, evidence = rag_query(question, embedded_chunks, k=3)
    print(f"\nAnswer:\n{answer}")
    print("\nEvidence pages:", ", ".join(str(item["page"]) for item in evidence))

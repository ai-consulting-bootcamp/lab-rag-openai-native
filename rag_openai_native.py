
from pathlib import Path
import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# Set up OpenAI client
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load source documents
pdf_text = Path("trustworthy_ai_pdf.txt").read_text(encoding="utf-8")
podcast_text = Path("trustworthy_ai_podcast.txt").read_text(encoding="utf-8")

# Recursive chunking
def split_text(text, chunk_size=1000, overlap=200):
    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_recursive(text, separators):
        if len(text) <= chunk_size:
            return [text]

        if not separators:
            return [
                text[i:i + chunk_size]
                for i in range(0, len(text), chunk_size - overlap)
            ]

        separator = separators[0]
        parts = text.split(separator)

        if len(parts) == 1:
            return split_recursive(text, separators[1:])

        chunks = []
        current = ""

        for part in parts:
            candidate = current + separator + part if current else part

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part

        if current:
            chunks.append(current)

        return chunks

    return split_recursive(text, separators)


pdf_chunks = split_text(pdf_text)
podcast_chunks = split_text(podcast_text)
chunks = pdf_chunks + podcast_chunks

print("PDF chunks:", len(pdf_chunks))
print("Podcast chunks:", len(podcast_chunks))
print("Total chunks:", len(chunks))


# Generate embeddings
def get_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [item.embedding for item in response.data]


chunk_embeddings = get_embeddings(chunks)

print("Embeddings generated:", len(chunk_embeddings))


# Vector search
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve_top_k(query_embedding, chunk_embeddings, chunks, k=3):
    scores = [
        cosine_similarity(query_embedding, embedding)
        for embedding in chunk_embeddings
    ]

    ranked = sorted(
        zip(scores, chunks),
        key=lambda item: item[0],
        reverse=True
    )

    return ranked[:k]


# RAG query function
def rag_query(question, chunk_embeddings, chunks, k=3):
    query_embedding = get_embeddings([question])[0]

    results = retrieve_top_k(
        query_embedding,
        chunk_embeddings,
        chunks,
        k=k
    )

    context = "\n\n".join(chunk for _, chunk in results)

    prompt = f"""Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content, results


# Test RAG
question = "What does Robust AI mean?"

answer, retrieved_chunks = rag_query(
    question,
    chunk_embeddings,
    chunks
)

print("\nQuestion:", question)
print("\nRetrieved evidence:")

for score, chunk in retrieved_chunks:
    print("\nSimilarity:", round(score, 4))
    print(chunk[:500])

print("\nFinal answer:")
print(answer)

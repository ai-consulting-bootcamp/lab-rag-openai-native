 ####Open daarna rag_openai_native.py. Jouw eerste taak is:
##1. Importeer json en Path.
##2. Lees data/pdf_chunks_pagewise.json als UTF-8.
##3. Zet de inhoud met json.loads() om naar Python-data.
##4. Print het aantal chunks en de eerste chunk.#####

import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
import json



from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

with open(PROJECT_ROOT / "data" / "pdf_chunks_pagewise.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Aantal chunks: {len(chunks)}")
print(f"Eerste chunk: {chunks[0]}")




print (f"Aantal chunks: {len(chunks)}")
print (f"Eerste chunk: {chunks[0]}")



##pogng 2
##Voeg na het inladen een lus toe die:

for chunk in chunks:
    chunk["id"] = (
        f"pdf-p{chunk['page']}-c{chunk['chunk_on_page']}"
    )
    chunk["source"] = "Trustworthy_AI_Framework.pdf"

print(f"Aantal chunks: {len(chunks)}")
print("Eerste chunk:", chunks[0])




##1. Elke chunk een ID geeft, bijvoorbeeld pdf-p1-c1, op basis van page en chunk_on_page.
###2. De bron vastlegt als Trustworthy_AI_Framework.pdf.
##3. De bestaande tekst en paginavelden behoudt.
##f"pdf-p{chunk['page']}-c{chunk['chunk_on_page']}"



###e teksten klaarzetten voor één gezamenlijke embedding-aanroep.

texts = [chunk["text"] for chunk in chunks]

print(f"Teksten klaar voor embeddings: {len(texts)}")
print("Eerste tekst:", texts[0][:100])




load_dotenv(Path(__file__).resolve().parent / ".env")

client = OpenAI(timeout=60, max_retries=1)
embedding_model = "text-embedding-3-small"

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

cache_path = output_dir / "embeddings.json"

if cache_path.exists():
    cache = json.loads(cache_path.read_text(encoding="utf-8"))

    if cache["model"] != embedding_model or cache["texts"] != texts:
        raise ValueError(
            "De opgeslagen embeddings horen bij andere teksten of een ander model."
        )

    embeddings = np.array(cache["embeddings"], dtype=float)
    print("Bestaande embeddings geladen.")

else:
    response = client.embeddings.create(
        model=embedding_model,
        input=texts,
    )

    ordered_results = sorted(response.data, key=lambda item: item.index)
    embeddings = np.array(
        [item.embedding for item in ordered_results],
        dtype=float,
    )

    cache_path.write_text(
        json.dumps({
            "model": embedding_model,
            "texts": texts,
            "embeddings": embeddings.tolist(),
        }),
        encoding="utf-8",
    )

    print("Embeddings gemaakt en opgeslagen.")

print("Vorm:", embeddings.shape)




####oeken we lokaal met NumPy, zonder Pinecone.

def retrieve_top_k(question, k=3):
    # Zet de vraag om met hetzelfde embeddingmodel.
    response = client.embeddings.create(
        model=embedding_model,
        input=question,
    )
    query_vector = np.array(response.data[0].embedding, dtype=float)

    # Cosine similarity: vergelijk de richting van de vectoren.
    scores = (embeddings @ query_vector) / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(query_vector)
    )

    best_indices = np.argsort(scores)[::-1][:k]

    return [
        {
            **chunks[int(i)],
            "score": float(scores[i]),
        }
        for i in best_indices
    ]


question = "What are the three components of trustworthy AI?"
retrieved = retrieve_top_k(question)

print("\nVraag:", question)

for chunk in retrieved:
    print(
        f"\n[{chunk['id']}] "
        f"Pagina {chunk['page']} — score {chunk['score']:.4f}"
    )
    print(chunk["text"])


    PROJECT_ROOT = Path(__file__).resolve().parent

instructions = (
    PROJECT_ROOT / "prompts" / "rag_answer.md"
).read_text(encoding="utf-8")


# Geef elk bronstuk een herkenbaar label.
context = "\n\n".join(
    f"[{chunk['id']}] Source: {chunk['source']}, "
    f"page: {chunk['page']}\n{chunk['text']}"
    for chunk in retrieved
)

# Genereer een antwoord met de gevonden bronnen als context.
answer_response = client.responses.create(
    model=os.getenv("OPENAI_TEXT_MODEL", "gpt-6-luna"),
    instructions=instructions,
    input=f"CONTEXT:\n{context}\n\nQUESTION:\n{question}",
)

answer = answer_response.output_text.strip()

if not answer:
    raise ValueError("Het model gaf een leeg antwoord.")

print("\n--- ANSWER ---")
print(answer)



###eenvoudige bron-ID-check toe:

import re

valid_ids = {chunk["id"] for chunk in retrieved}
cited_ids = set(re.findall(r"\[(pdf-p\d+-c\d+)\]", answer))
unknown_ids = cited_ids - valid_ids

print("\n--- SOURCE CHECK ---")

if unknown_ids:
    print("FAIL: onbekende bron-ID's:", sorted(unknown_ids))
elif not cited_ids:
    print("REVIEW: geen bronverwijzingen gevonden.")
else:
    print("PASS: de herkende bron-ID's staan in de opgehaalde context.")

print("Menselijke controle nodig: ondersteunt elke bron de bijbehorende claim?")

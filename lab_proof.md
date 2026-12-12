# Lab Proof: RAG with OpenAI Native Implementation

## Learning objective

This project implements a small, inspectable RAG pipeline using OpenAI APIs directly. A question is embedded, matched against stored document embeddings with cosine similarity, and answered using only the retrieved source context.

The proof below traces one successful question from source document to retrieval evidence to final answer. It also records an unsupported-question test to show how the system handles missing evidence.

## Source and implementation

Source document:

- [`data/ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf`](data/ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf)

Implementation:

- [`rag_openai_native.py`](rag_openai_native.py) — PDF extraction, page-aware chunking, embeddings, cosine-similarity retrieval, and grounded answer generation.
- [`data/chunk_embeddings.json`](data/chunk_embeddings.json) — 61 chunk records with source metadata and embeddings.
- [`streamlit_app.py`](streamlit_app.py) — optional interactive HUD interface for querying the indexed document and inspecting evidence.
- [`requirements.txt`](requirements.txt) — Python dependencies for the pipeline and optional interface.

The source PDF contains 41 pages. The preparation step produced 61 chunks, preserving the source filename and page number for each chunk. Embeddings were generated with `text-embedding-3-small`, producing 1,536-dimensional vectors.

## Workflow

```text
PDF pages
  -> page-aware text chunks
  -> text-embedding-3-small vectors
  -> cosine-similarity retrieval
  -> top-k source context
  -> gpt-4o-mini answer constrained to that context
```

The answer prompt instructs the model to use only the supplied context, cite relevant page numbers, and return `I don't know.` when the context does not support an answer.

## Successful run

### Query

```text
What makes an AI system trustworthy?
```

### Retrieval evidence

The system returned three evidence packets:

| Rank | Page | Similarity | Evidence focus |
|---:|---:|---:|---|
| 1 | 23 | 0.7189 | Architectures for Trustworthy AI, including whitelist and blacklist constraints |
| 2 | 24 | 0.6978 | Testing and validating AI systems throughout their lifecycle |
| 3 | 22 | 0.6555 | Auditing and assessing/minimising negative impacts |

The best retrieval score was `0.7189`, displayed by the interface as a `71%` retrieval signal. The retrieved passages were supplied to the language model as the answer context.

### Final output

The system answered that trustworthy AI requires a combination of technical and non-technical methods, including:

- architectures with explicit behavioural constraints;
- ethics and rule-of-law requirements incorporated by design;
- explainability;
- continuous testing and validation;
- quality-of-service indicators for security, safety, functionality, and reliability;
- regulation and codes of conduct; and
- impact assessments for potential negative effects.

The answer cited pages 22–24, matching the retrieved source material.

### Successful-run screenshots

- [Successful query — full interface](output/succesfull_query.png)
- [Successful query — interface view](output/succesfull_query_1.png)
- [Successful query — evidence view](output/succesfull_query_2.png)
- [Successful query — output view](output/succesfull_query_3.png)

## Failure and limitation test

### Unsupported query

```text
What is the capital of France?
```

### Observed retrieval behavior

The system still returned three chunks because the current implementation always returns the requested `top_k` results:

| Rank | Page | Similarity | Match classification |
|---:|---:|---:|---|
| 1 | 11 | 0.1191 | Weak match |
| 2 | 12 | 0.1025 | Weak match |
| 3 | 12 | 0.0929 | Weak match |

The passages concerned EU fundamental rights and Trustworthy AI, not France.

### Final output

```text
I don't know.
```

This is the intended grounded behavior: irrelevant evidence is retrieved, but the answer generator does not invent an answer that is absent from the document.

### Failure-case screenshot

- [Unsupported query with weak evidence and guarded answer](output/failure_case.png)

## Limitation and possible improvement

The retriever currently always supplies `top_k` chunks, even when every similarity score is very low. This can expose unrelated passages to the answer model and makes the evidence panel look populated for an out-of-scope question.

A targeted improvement would be a minimum similarity threshold. For example, if the highest score is below a chosen threshold, the system could skip generation and return `I don't know.` with a message that no sufficiently relevant evidence was found. A reranker or hybrid keyword/semantic search could further improve retrieval quality.

## Reproduction

With the required packages installed and `OPENAI_API_KEY` configured locally:

```bash
python -m pip install -r requirements.txt
python rag_openai_native.py
```

To run the optional interface:

```bash
python -m streamlit run streamlit_app.py
```

Secrets are kept out of the repository. The `.env` file is not included in this submission.


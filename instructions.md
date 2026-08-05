# RAG with the training wheels off

> **How you'll submit this lab**
>
> This repo is your lab. Fork it, do the work described below in your fork, then open a pull
> request back into this repository. An AI reviewer will check your PR against `rubric.md` and
> leave feedback directly on the PR. See `README.md` for the full workflow.

## Learning Goal

You will build or evaluate one RAG with OpenAI (Native Implementation) path and prove the answer is grounded in inspectable evidence.

## Working Context

This lab focuses on the chain between source material, tool behavior, and final answer.
You keep the system small enough to trace one query, one retrieval or tool step, and one final output.
The proof should show grounding, not just a successful response.

## Proof of Learning

Submit one `lab_proof.md` with the code or workflow, one query, retrieved or tool evidence, final output, and one failure or limitation.

## Pseudocode

```text
INPUT: source documents, tool result, or user query
DECIDE: retrieval, tool, agent, or guardrail path
BUILD: prepare source -> run path -> capture output
VERIFY: inspect evidence that supports the answer
EXPLAIN: identify one grounding risk or failure mode
```

## Prompt Discipline

Use AI for review, debugging, or critique. Do not ask it to produce the final artifact or final answer.

```text
Role: Retrieval or agent reviewer
Task: Review my plan for grounding and verification.
Inputs: source material, query, tool path, and proof evidence.
Constraints: Do not produce the final answer. Identify weak grounding and missing traces.
Output format: three grounding risks, two trace checks, and one simplification.
Verification: Name the evidence that ties the answer to the source.
```

## Build

## Step-by-Step Instructions

### Step 1: Setup and Document Preparation

Do: Set up your environment and prepare documents for RAG.

Do:
1. Create a new notebook or Python file: `rag_openai_native.py`
2. Install required packages:
   ```bash
   pip install openai numpy python-dotenv pypdf tiktoken
   ```
3. Load and chunk your documents (use chunking strategies from previous lab)
4. Set up OpenAI API client

---

### Step 2: Generate Embeddings

Do: Create embeddings for all document chunks using OpenAI's embedding model.

Do:
1. Use OpenAI's `text-embedding-3-small` or `text-embedding-3-large` model
2. Generate embeddings for all chunks
3. Store embeddings with their corresponding text

**Optimization tip:** For production, batch your embedding requests:

---

### Step 3: Implement Vector Search

Do: Create a function to find the most relevant chunks for a query.

Do:
1. Embed the user's query using the same embedding model from Step 2
2. Calculate cosine similarity between the query embedding and every stored chunk embedding
3. Sort by similarity score and return the top-k chunks

**Hint:** NumPy's dot product is an efficient way to compute cosine similarity if your vectors are already normalized (divide each embedding vector by its L2 norm first). Alternatively, use `numpy.linalg.norm` to normalise and then compute dot products in a single array operation.

```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve_top_k(query_embedding, chunk_embeddings, chunks, k=3):
    scores = [cosine_similarity(query_embedding, emb) for emb in chunk_embeddings]
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in ranked[:k]]
```

**Checkpoint:** Test with a sample query. The returned chunks should be topically relevant to the question.

---

### Step 4: Build RAG Query Function

Do: Create a complete RAG function that retrieves context and generates answers.

Do:
1. Embed the user query (reuse your embedding function from Step 2)
2. Call your `retrieve_top_k` function to get the most relevant chunks
3. Build a prompt that includes the retrieved context and the user question
4. Call `openai.chat.completions.create` (or the equivalent) to generate an answer

**Hint:** A simple prompt structure that works well:

```python
def rag_query(question, chunk_embeddings, chunks, k=3):
    query_emb = get_embedding(question)
    top_chunks = retrieve_top_k(query_emb, chunk_embeddings, chunks, k=k)
    context = "\n\n".join(top_chunks)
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
    return response.choices[0].message.content
```

**Checkpoint:** Ask 2-3 questions about your document and verify the answers are grounded in the retrieved chunks.

You can optionally add a simple Gradio or Streamlit interface to test interactively, but that is NOT required.

---

## Submission Guidelines


## Extension Activities (Optional)

1. **Add reranking:** Use Cohere or another reranker to improve retrieval quality
2. **Implement hybrid search:** Combine keyword search with semantic search
3. **Add conversation memory:** Maintain context across multiple questions
4. **Optimize costs:** Implement caching, batch processing, and token optimization
5. **Add evaluation metrics:** Measure retrieval accuracy and answer quality

---

## Resources

- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [OpenAI Chat API Reference](https://platform.openai.com/docs/api-reference/chat)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Cosine Similarity Explained](https://www.machinelearningplus.com/nlp/cosine-similarity/)

---

## Troubleshooting

**Issue:** Embeddings are slow to generate
- **Solution:** Use batch processing and consider using `text-embedding-3-small` for faster/cheaper embeddings

**Issue:** Retrieved chunks aren't relevant
- **Solution:** Try different chunk sizes, increase `top_k`, or use reranking

**Issue:** Answers are too generic
- **Solution:** Improve your prompt, increase context window, or use a better model (gpt-4o instead of gpt-4o-mini)

**Issue:** Running out of tokens
- **Solution:** Reduce chunk size, limit `top_k`, or truncate context before sending to LLM

## Verify

The reviewer can trace one answer back to retrieved content, tool output, or guardrail evidence.

## Explain

Where could the system produce a plausible but unsupported answer?

## Submission Sanity Check

Before you submit:
- Keep only files for this lab.
- Name files clearly.
- Remove secrets, API keys, tokens, and unrelated data.
- Make `lab_proof.md` the entry point for the reviewer.

## Optional Stretch

- Add one targeted improvement: better chunking, reranking, a guardrail, a trace view, or a failure-case test.
- Create a small demo UI with vibecoding only if it helps inspect sources and answers. Deploy only if it can run safely without exposed secrets.

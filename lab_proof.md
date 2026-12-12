# Lab Proof — RAG with OpenAI (Native Implementation)

## 1. Objective

Build a Retrieval-Augmented Generation (RAG) system using OpenAI embeddings and chat completion.

## 2. Files

- `rag_openai_native.py` — Python implementation of the RAG workflow.
- `trustworthy_ai_pdf.txt` — Extracted text from the Trustworthy AI PDF.
- `trustworthy_ai_podcast.txt` — Podcast transcript used as a second source.
- `Trustworthy_AI_Framework.pdf` — Original PDF source.
- `The_Blueprint_For_Trustworthy_AI_compressed.mp3` — Compressed podcast audio source.

## 3. Workflow

1. Loaded the PDF text and podcast transcript.
2. Split both documents into chunks using recursive splitting.
3. Generated embeddings for all chunks with `text-embedding-3-small`.
4. Embedded the user question using the same model.
5. Calculated cosine similarity between the question embedding and all chunk embeddings.
6. Retrieved the three most relevant chunks.
7. Passed the retrieved context to `gpt-4o-mini` with instructions to answer only from the context and say "I don't know" if the answer was not available.

## 4. Test Query and Retrieved Evidence

**Question:**

What does Robust AI mean?

**Retrieved evidence:**

The highest-ranked PDF chunk (similarity: 0.5136) defines robustness as:

"The ability of a system to operate safely and reliably, handling errors or attacks without causing unintentional harm."

A second retrieved chunk (similarity: 0.4971) discusses human control and system resilience.

A third retrieved chunk (similarity: 0.4562) discusses Robust AI from both technical and social perspectives.

## 5. Final Output

Robust AI refers to the ability of a system to operate safely and reliably, handling errors or attacks without causing unintentional harm. It implies that the AI must be resilient to attacks and must have fallback plans to switch from statistical to rule-based procedures if it fails, ensuring accuracy and reliability across a range of inputs.

## 6. Failure or Limitation

During setup, the script initially used an incorrect PDF text filename, which caused a `FileNotFoundError`. The filename was corrected to `trustworthy_ai_pdf.txt`.

The implementation also generates embeddings again whenever the script runs, rather than saving them in persistent vector storage.

## 7. Supporting Files

- [Python implementation](rag_openai_native.py)
- [PDF extracted text](trustworthy_ai_pdf.txt)
- [Podcast transcript](trustworthy_ai_podcast.txt)
- [Original PDF](Trustworthy_AI_Framework.pdf)
- [Compressed podcast audio](The_Blueprint_For_Trustworthy_AI_compressed.mp3)

## 8. Verification and Unsupported Answers

The answer to "What does Robust AI mean?" can be traced to the retrieved PDF chunk defining robustness as the ability to operate safely and reliably while handling errors or attacks without causing unintentional harm.

The system could still produce a plausible but unsupported answer if the retrieved chunks are incomplete, only loosely related to the question, or do not contain enough information. The language model might add details that are not explicitly supported by the retrieved context, even when instructed to use only that context.
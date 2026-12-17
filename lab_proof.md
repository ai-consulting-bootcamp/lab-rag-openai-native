# RAG Lab Proof

## Lab Goal and Artifact

Goal: Build a native OpenAI RAG pipeline that retrieves grounded answers from
a PDF and podcast transcript.

Artifact changed: `rag_openai_native.py`

## Query

What are the three key components of Trustworthy AI?

## Run Diagnostics

- Total chunks: 204
- PDF chunks: 186
- Podcast transcript chunks: 18
- Embeddings generated: 204
- Embedding dimensions: 1536
- Embedding batches: 3

## Retrieved Evidence

### Evidence 1

- Chunk ID: `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf-0021`
- Source: `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf`
- Similarity score: `0.7852`
- Relevant text:

  > 1. it should be lawful, complying with all applicable laws and regulations;
  > 2. it should be ethical, ensuring adherence to ethical principles and values; and
  > 3. it should be robust, both from a technical and social perspective, since, even with good intentions, AI systems can cause unintentional harm.

### Evidence 2

- Chunk ID: `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf-0020`
- Source: `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf`
- Similarity score: `0.7342`
- Relevant text:

  > To help Europe realise those benefits, our vision is to ensure and scale Trustworthy AI.

### Evidence 3

- Chunk ID: `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf-0180`
- Source: `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf`
- Similarity score: `0.7341`
- Relevant text:

  > Trustworthy AI has three components: (1) it should be lawful, ensuring compliance with all applicable laws and regulations (2) it should be ethical, demonstrating respect for, and ensure adherence to, ethical principles and values and (3) it should be robust, both from a technical and social perspective, since, even with good intentions, AI systems can cause unintentional harm.

## Final Answer

The three key components of Trustworthy AI are:

1. It should be lawful, ensuring compliance with all applicable laws and regulations.
2. It should be ethical, demonstrating respect for, and ensuring adherence to, ethical principles and values.
3. It should be robust, both from a technical and social perspective, since AI systems can cause unintentional harm.

The answer cited source ID `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf-0021`.

## Grounding Verification

The answer is supported by the retrieved evidence. Evidence 1 directly lists
the three components, and Evidence 3 independently states the same three-part
definition. The exact supporting sentence was also searched in the original
PDF and found there.

Conclusion: **Supported**

## Potential Grounding Risk

The system could produce a plausible but unsupported answer when the retrieved
chunks are related to the question but do not contain enough information to
answer it. In that situation, the model might rely on its general knowledge,
combine partial facts, or infer information that is not present in the
documents. This could happen because the top three chunks are not relevant
enough, information was split across chunks, or PDF extraction lost important
text. The unsupported-question test demonstrates one successful safeguard,
but it does not guarantee that every unsupported answer will be rejected.

## Limitation or Failure Case

The current chunk metadata preserves the source filename and chunk ID, but not
the PDF page number. Therefore, the evidence can be traced to the original
file and exact text excerpt, but not directly to a page number.

## Unsupported-Question Test

Test question:

> What is the recipe for chocolate cake?

Observed answer:

> I don't know.

Result: **Passed**

The question was unrelated to the source documents. The system correctly
declined to invent an answer when the requested information was not present in
the retrieved context.

## Reusable Rule

Always return retrieved source IDs, filenames, similarity scores, and text
alongside the generated answer so the answer can be manually verified.

# RAG with OpenAI — Native Implementation

The implementation returned a source-supported answer for one
question and declined to invent an answer for another. These two
examples demonstrate the workflow, not general reliability. Not really reliable

## Code and source

- [Python implementation](rag_openai_native.py)
- [Answer instructions](prompts/rag_answer.md)
- [Source chunks](data/pdf_chunks_pagewise.json)
- [Dependencies](requirements.txt)

The source consists of 25 page-aware chunks extracted through OCR
from Trustworthy_AI_Framework.pdf in the previous chunking lab.

Each chunk retains its text, page number and source filename.
Stable IDs, such as pdf-p2-c1, connect retrieved evidence to answers.

OpenAI text-embedding-3-small generates the embeddings. Document
embeddings are cached locally. NumPy calculates cosine similarity
and selects the three highest-scoring chunks. The retrieved text
and question are then passed to the OpenAI Responses API.

## Query 1: Grounded answer

Question: What are the three components of trustworthy AI?

[Full run evidence](outputs/grounded_run.txt)

The highest-ranked result was pdf-p2-c1, page 2, with a cosine
similarity score of approximately 0.6803.

The generated answer named lawful AI, ethical AI and robust AI,
citing [pdf-p2-c1].

## Query 2: Missing information

Question: What is the exact budget allocated to implementing
these guidelines?

[Full run evidence](outputs/missing_answer_run.txt)

The retrieved chunks discussed implementation methods and
requirements but did not provide an exact budget.

The model answered: "I don't know based on the provided sources."
It did not invent a budget.

This establishes that the answer was unavailable in the retrieved
context. It does not establish that no budget appears anywhere
in the complete source material.

## Human verification

Comparing the displayed evidence with the first answer shows that
pdf-p2-c1 explicitly lists:

1. Lawful AI
2. Ethical AI
3. Robust AI

These labels support the generated answer.

For the budget question, the displayed retrieved passages contain
no budget amount. Abstaining was appropriate for that context.

The automated source check confirmed that recognised citation IDs
belonged to the retrieved chunks. It did not verify whether every
claim was supported by the cited text.

## Failure or limitation

OCR introduced errors, including "Al" instead of "AI", and mixed
text from different columns. Retrieval and generation can therefore
operate on imperfect evidence.

Similarity scores measure vector similarity, not factual accuracy.
The system returns three matches even when some are only loosely
relevant.

A valid citation can still accompany an unsupported claim.
The citation checker also recognises only the expected ID pattern;
it is not a comprehensive citation validator.

Only two questions were tested. No broader accuracy benchmark or
independent automated claim verification was performed.

## My own adjustments and recommendations

The implementation was developed with AI assistance, including
code examples and debugging guidance. I executed the runs locally;
the linked evidence records their actual outputs.

Adjustments included:
- Preserving page metadata and assigning stable chunk IDs.
- Caching embeddings to avoid repeatedly embedding unchanged text.
- Keeping answer instructions in a separate Markdown file.
- Adding instructions for uncertainty and a final model self-check.
- Checking recognised citation IDs against retrieved sources.
- Testing a question that could not be answered from retrieved context.

Recommended next improvements:
- Check OCR reading order against the original PDF.
- Test more answerable and unanswerable questions.
- Save model details, prompt version and results in a structured trace.
- Review whether each cited passage supports its associated claim.
- Remove duplicate debug prints to make execution evidence clearer.

A model self-check is useful guidance, but it does not replace
independent source verification.



## Overall assessment

My assessment is skeptical. The pipeline runs and produced a
source-supported answer in one example and an appropriate abstention
in another. This is insufficient evidence of reliable performance.

OCR errors, imperfect retrieval and limited citation validation remain
unresolved. A valid source ID does not prove that the cited text supports
the answer. I would reallly not use this implementation for decision-making
without better source preparation and broader evaluation.
## way froward and QAQC
# Lab proof: RAG with OpenAI (native)

Files: [rag_openai_native.py](rag_openai_native.py) (code), [data/pdf_pages.json](data/pdf_pages.json) (source: 15 slides of the Trustworthy AI PDF from the chunking lab), [data/chunks_with_embeddings.json](data/chunks_with_embeddings.json) (chunks + embeddings), [outputs/runs.json](outputs/runs.json) (all runs with retrieved chunks and answers).

## Code / workflow
I reused the slide text from the chunking lab and made one chunk per slide, labelled `slide-1` to `slide-15`. Every slide is under 1,000 characters, so none needed splitting, and the label makes each answer easy to check against the PDF.

The chunks are embedded once with `text-embedding-3-small` and saved, so later runs don't call the API again. For each question, the code embeds it with the same model, scores every chunk with cosine similarity in NumPy and keeps the top 3. `gpt-4o-mini` then answers with the lab's "use ONLY the context" prompt, plus one extra instruction to cite the slide. Unlike the lab's example code, the search returns each chunk's label and score, so the evidence is printed and saved next to the answer.

Run with `python rag_openai_native.py`. I tested 4 questions; all are in `outputs/runs.json`.

## One run
**Input:** "What should happen if an AI system stops working properly?"

**Evidence:** slide-6 (0.528), slide-7 (0.449), slide-15 (0.441)

**Output:** "Fallback Plans should be implemented, which involve switching from statistical to rule-based procedures if the system fails [slide-6]."

The answer matches slide-6: "Fallback Plans: Switching from statistical to rule-based procedures if the system fails." I picked this run because the question shares almost no words with the slide, so it shows the search finding meaning, not matching words. The other passing runs: a question using the slide's exact wording, and one about AI Act fines (not in the slides), where the model correctly said "I don't know."

## Failure
**Input:** "What are the 7 requirements for trustworthy AI and what does each one involve?"

**Evidence:** slide-2 (0.720), slide-5 (0.712), slide-12 (0.616)

The 7 requirements are named on slide-5 but explained on slides 6 to 9, and none of those were retrieved. The model still explained all 7, using its own knowledge, and cited only slide-5. The answer looks complete and sourced but most of it is not in the retrieved chunks.

The cause is that the search always returns 3 chunks, and this answer needs 5. Slides 2 and 12 beat the detail slides because every slide in the deck is about trustworthy AI, so general slides score high on any question.

## Where could it produce a plausible but unsupported answer?
When the answer needs more chunks than top-k returns, as in the failure above, and when a cited slide doesn't actually contain the claim, since nothing in the code checks citations. Raising k for list-type questions, or checking each claim against its cited slide, would reduce both.

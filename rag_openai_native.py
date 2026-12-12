"""Document preparation for the OpenAI-native RAG lab.

This first stage only loads the source PDF and creates inspectable chunks.
Embeddings, retrieval, and answer generation will be added in later steps.
"""

from pathlib import Path

from pypdf import PdfReader


PDF_PATH = Path(__file__).parent / "data" / (
    "ai_hleg_ethics_guidelines_for_trustworthy_ai-en_"
    "87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf"
)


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


if __name__ == "__main__":
    chunks = load_and_chunk_pdf(PDF_PATH)

    print(f"Source: {PDF_PATH.name}")
    print(f"Pages: {len(PdfReader(str(PDF_PATH)).pages)}")
    print(f"Chunks: {len(chunks)}")

    if chunks:
        first = chunks[0]
        print(f"First chunk: page {first['page']}, {len(first['text'].split())} words")
        print(first["text"][:500])

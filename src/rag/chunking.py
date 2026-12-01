from pathlib import Path


def load_markdown_documents(folder: str = "knowledge_base") -> list[dict]:
    """Load approved Markdown knowledge-base files only."""
    documents = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append({"source": path.as_posix(), "text": text})
    return documents


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Create word-based chunks with overlap for local retrieval."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def make_chunks(documents: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """Attach source and chunk ID metadata to every chunk."""
    chunks = []
    for document in documents:
        for number, text in enumerate(chunk_text(document["text"], chunk_size, overlap), start=1):
            chunks.append({
                "chunk_id": f"{Path(document['source']).stem}_chunk_{number}",
                "source": document["source"],
                "text": text,
                "chunk_size": chunk_size,
                "overlap": overlap,
            })
    return chunks

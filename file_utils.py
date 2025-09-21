"""
File processing utilities for text file ingestion
"""

from pathlib import Path
from typing import Iterable, List, Tuple


def iter_text_files(root: Path) -> Iterable[Path]:
    """Yield .txt and .md files recursively under root."""
    if not root.exists():
        return
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            yield path


def read_file_text(path: Path) -> str:
    """Read file as UTF-8, ignoring errors to be robust against odd encodings."""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        raise RuntimeError(f"Failed to read {path}: {exc}")


def batched(iterable: List, batch_size: int) -> Iterable[List]:
    """Yield successive batches from a list."""
    total = len(iterable)
    for i in range(0, total, batch_size):
        yield iterable[i : i + batch_size]


def process_files_to_documents(files: List[Path], data_dir: Path, batch_size: int, 
                              client, embedding_model: str, embedding_dim: int) -> List[dict]:
    """Process files into documents with embeddings.
    
    Args:
        files: List of file paths to process
        data_dir: Base directory for relative paths
        batch_size: Batch size for embedding generation
        client: OpenAI client
        embedding_model: Model name for embeddings
        embedding_dim: Expected embedding dimension
        
    Returns:
        List of document dictionaries ready for MongoDB insertion
    """
    from embeddings import embed_texts
    from datetime import datetime, timezone
    
    file_docs: List[dict] = []
    total_files = 0
    
    # Process files in batches
    for batch in batched(files, batch_size):
        # Read all files in this batch
        file_texts = []
        for file_path in batch:
            rel_path = str(file_path.relative_to(data_dir))
            text = read_file_text(file_path)
            file_texts.append((file_path, rel_path, text))
        
        # Generate embeddings for this batch
        texts_only = [text for _, _, text in file_texts]
        vectors = embed_texts(client, embedding_model, texts_only, embedding_dim)
        
        # Create documents for this batch
        ts = datetime.now(timezone.utc)
        for i, ((file_path, rel_path, text), vec) in enumerate(zip(file_texts, vectors)):
            _id = f"{rel_path}::file"
            file_docs.append({
                "_id": _id,
                "text": text,
                "filename": file_path.name,
                "path": str(file_path.resolve()),
                "chunk_index": total_files + i,
                "embedding": vec,
                "created_at": ts,
            })
        
        total_files += len(batch)
    
    return file_docs

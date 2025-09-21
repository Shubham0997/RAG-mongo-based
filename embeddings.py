"""
OpenAI Embedding utilities for vector generation
"""

import time
from typing import List, Optional

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


def create_openai_client(api_key: str, organization: Optional[str], project: Optional[str]) -> OpenAI:
    """Create OpenAI API client."""
    if OpenAI is None:
        raise ImportError("OpenAI package not available. Run: pip install openai")
    
    return OpenAI(api_key=api_key, organization=organization, project=project)


def embed_texts(client: OpenAI, model: str, inputs: List[str], expected_dim: int, 
                max_retries: int = 3, base_delay: float = 1.0) -> List[List[float]]:
    """Embed a list of texts using OpenAI embeddings with retries and dimension validation."""
    attempt = 0
    while True:
        try:
            resp = client.embeddings.create(model=model, input=inputs)
            vectors = [d.embedding for d in resp.data]
            
            # Validate dimension
            for idx, vec in enumerate(vectors):
                if len(vec) != expected_dim:
                    raise RuntimeError(
                        f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)} for batch item {idx}. "
                        f"Ensure EMBEDDING_MODEL/EMBEDDING_DIM are compatible."
                    )
            return vectors
            
        except Exception as exc:
            attempt += 1
            if attempt >= max_retries:
                raise
            sleep_s = base_delay * (2 ** (attempt - 1))
            time.sleep(sleep_s)

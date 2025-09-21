"""
Configuration management for MongoDB Vector Ingestion Script
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass
class Config:
    """Configuration class for the MongoDB vector ingestion script."""
    data_dir: Path
    query: str
    k: int
    overwrite_index: bool
    batch_size: int
    openai_api_key: str
    openai_org: Optional[str]
    openai_project: Optional[str]
    mongodb_uri: str
    db_name: str
    collection_name: str
    embedding_model: str
    embedding_dim: int


def load_config_from_env_and_args(data_dir: str, query: str, k: int = 5, 
                                 overwrite_index: bool = False, batch_size: int = 16) -> Config:
    """Parse environment variables and create a Config object."""
    load_dotenv()

    # Get environment variables
    openai_api_key = os.environ.get("OPENAI_API_KEY", "")
    openai_org = os.environ.get("OPENAI_ORG")
    openai_project = os.environ.get("OPENAI_PROJECT")
    mongodb_uri = os.environ.get("MONGODB_URI", "")
    db_name = os.environ.get("DB_NAME", "")
    collection_name = os.environ.get("COLLECTION_NAME", "")
    embedding_model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    embedding_dim_str = os.environ.get("EMBEDDING_DIM", "1536")

    # Validate required environment variables
    if not openai_api_key:
        sys.exit("ERROR: OPENAI_API_KEY is not set in environment.")
    if not mongodb_uri:
        sys.exit("ERROR: MONGODB_URI is not set in environment.")
    if not db_name:
        sys.exit("ERROR: DB_NAME is not set in environment.")
    if not collection_name:
        sys.exit("ERROR: COLLECTION_NAME is not set in environment.")

    # Validate embedding dimension
    try:
        embedding_dim = int(embedding_dim_str)
    except ValueError:
        sys.exit("ERROR: EMBEDDING_DIM must be an integer.")

    return Config(
        data_dir=Path(data_dir),
        query=query,
        k=k,
        overwrite_index=overwrite_index,
        batch_size=max(1, batch_size),
        openai_api_key=openai_api_key,
        openai_org=openai_org,
        openai_project=openai_project,
        mongodb_uri=mongodb_uri,
        db_name=db_name,
        collection_name=collection_name,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
    )

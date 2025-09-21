"""
MongoDB Atlas Vector Ingestion & Search Script

Main entry point for ingesting text files into MongoDB Atlas with vector embeddings.
Each file is treated as a single chunk without further splitting.

Usage:
    python main.py --data_dir ./tool_chunks --query "sample query"
"""

import argparse
import sys
from pathlib import Path
from tqdm import tqdm

from config import load_config_from_env_and_args
from embeddings import create_openai_client
from file_utils import iter_text_files, process_files_to_documents
from mongodb_utils import (
    connect_to_mongodb, 
    upsert_documents, 
    create_vector_index, 
    run_vector_search, 
    print_results_table
)


def main():
    """Main function to orchestrate the vector ingestion process."""
    parser = argparse.ArgumentParser(
        description="Ingest text files into MongoDB Atlas with vector embeddings and run a sample search."
    )
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default="./tool_chunks", 
        help="Directory containing .txt/.md files (recursively read)"
    )
    parser.add_argument(
        "--query", 
        type=str, 
        required=True, 
        help="User query to run a sample $vectorSearch against the collection"
    )
    parser.add_argument(
        "--k", 
        type=int, 
        default=5, 
        help="Top-k results to return for sample search"
    )
    parser.add_argument(
        "--overwrite-index", 
        action="store_true", 
        help="If set, attempts to drop and recreate the vector search index"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=16, 
        help="Batch size for embedding requests"
    )

    args = parser.parse_args()

    # Load configuration
    try:
        cfg = load_config_from_env_and_args(
            data_dir=args.data_dir,
            query=args.query,
            k=args.k,
            overwrite_index=args.overwrite_index,
            batch_size=args.batch_size
        )
    except Exception as e:
        print(f"Configuration error: {e}")
        sys.exit(1)

    # Initialize OpenAI client
    try:
        client = create_openai_client(cfg.openai_api_key, cfg.openai_org, cfg.openai_project)
    except Exception as e:
        print(f"OpenAI client error: {e}")
        sys.exit(1)

    # Connect to MongoDB
    try:
        db, collection = connect_to_mongodb(cfg.mongodb_uri, cfg.db_name, cfg.collection_name)
    except Exception as e:
        print(f"MongoDB connection error: {e}")
        sys.exit(1)

    # Collect files
    files = list(iter_text_files(cfg.data_dir))
    if not files:
        print(f"No .txt or .md files found in {cfg.data_dir}.")
        return
    else:
        print(f"Found {len(files)} files. Starting ingestion...")

    # Process files into documents with embeddings
    try:
        file_docs = process_files_to_documents(
            files=files,
            data_dir=cfg.data_dir,
            batch_size=cfg.batch_size,
            client=client,
            embedding_model=cfg.embedding_model,
            embedding_dim=cfg.embedding_dim
        )
        
        # Upsert all file documents
        if file_docs:
            upsert_documents(collection, file_docs)
            print(f"Ingestion complete. Upserted files: {len(file_docs)}")
        else:
            print("No documents to upsert.")
            return

    except Exception as e:
        print(f"Error processing files: {e}")
        sys.exit(1)

    # Create/recreate vector index
    try:
        create_vector_index(
            db=db, 
            collection_name=cfg.collection_name, 
            index_name="vector_index", 
            embedding_dim=cfg.embedding_dim, 
            overwrite=cfg.overwrite_index
        )
    except Exception as e:
        print(f"Error creating vector index: {e}")
        # Continue execution as index creation might have manual fallback

    # Sample search
    try:
        print(f"\nRunning sample search for: {cfg.query}")
        results = run_vector_search(
            collection=collection,
            model_client=client,
            model_name=cfg.embedding_model,
            query=cfg.query,
            k=cfg.k,
            expected_dim=cfg.embedding_dim
        )
        print_results_table(results)

        # Print highest scored chunk text as a preview
        if results:
            top_id = results[0].get("_id")
            try:
                top_doc = collection.find_one({"_id": top_id}, {"text": 1, "_id": 0})
                if top_doc and isinstance(top_doc.get("text"), str):
                    print("\nTop match text:\n" + "-" * 16)
                    print(top_doc["text"])
                else:
                    print("\nTop match text not found or empty.")
            except Exception as exc:
                print(f"\nFailed to fetch top match text: {exc}")

    except Exception as e:
        print(f"Error running search: {e}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

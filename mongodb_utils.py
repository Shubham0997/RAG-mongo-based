"""
MongoDB utilities for vector ingestion and search
"""

import json
from typing import List, Dict, Any

from pymongo import MongoClient, UpdateOne
from pymongo.errors import OperationFailure


def connect_to_mongodb(mongodb_uri: str, db_name: str, collection_name: str):
    """Connect to MongoDB and return database and collection objects."""
    mongo_client = MongoClient(mongodb_uri)
    db = mongo_client[db_name]
    collection = db[collection_name]
    return db, collection


def upsert_documents(collection, docs: List[dict]) -> None:
    """Upsert documents via bulk_write for efficiency."""
    operations = []
    for doc in docs:
        _id = doc["_id"]
        operations.append(
            UpdateOne({"_id": _id}, {"$set": doc}, upsert=True)
        )
    if operations:
        collection.bulk_write(operations, ordered=False)


def create_vector_index(db, collection_name: str, index_name: str, embedding_dim: int, overwrite: bool) -> None:
    """Create (or recreate) Atlas Vector Search index programmatically.

    If creation fails due to OperationFailure or permission/unsupported, prints a UI fallback JSON.
    """
    definition = {
        "mappings": {
            "dynamic": True,
            "fields": {
                "embedding": {
                    "type": "knnVector",
                    "dimensions": embedding_dim,
                    "similarity": "cosine",
                }
            },
        }
    }

    try:
        if overwrite:
            try:
                print(f"Attempting to drop existing search index '{index_name}' if it exists...")
                db.command({"dropSearchIndex": collection_name, "name": index_name})
                print("Existing index dropped.")
            except OperationFailure:
                # It's okay if it doesn't exist
                print("No existing index to drop or insufficient privileges; continuing to create.")

        print(f"Creating Atlas Vector Search index '{index_name}'...")
        db.command(
            {
                "createSearchIndexes": collection_name,
                "indexes": [
                    {
                        "name": index_name,
                        "definition": definition,
                    }
                ],
            }
        )
        print("Vector index created or already exists.")
    except OperationFailure as exc:
        print("Failed to create search index via API. You may lack permissions or the feature is unsupported in this cluster.")
        print("Please create the index via Atlas UI using the following configuration:")
        ui_json = {
            "name": index_name,
            "definition": definition,
            "type": "search",
            "collectionName": collection_name,
        }
        print(json.dumps(ui_json, indent=2))
        print(
            "Steps to create in Atlas UI:\n"
            "1) In Atlas, go to Collections -> your database -> your collection.\n"
            "2) Open the Search Indexes tab. Click 'Create Search Index'.\n"
            "3) Choose 'JSON Editor' and paste the JSON above (name + definition).\n"
            "4) Save and wait for the index to finish building."
        )
        print(f"Detailed error: {exc}")


def run_vector_search(collection, model_client, model_name: str, query: str, k: int, expected_dim: int) -> List[dict]:
    """Run a sample vector search using $vectorSearch pipeline and return results."""
    from embeddings import embed_texts
    
    query_vec = embed_texts(model_client, model_name, [query], expected_dim)[0]

    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "embedding",
                "queryVector": query_vec,
                "numCandidates": max(k * 20, 100),
                "limit": k,
            }
        },
        {
            "$project": {
                "_id": 1,
                "filename": 1,
                "chunk_index": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    return list(collection.aggregate(pipeline))


def print_results_table(results: List[dict]) -> None:
    """Pretty-print aggregation results in a readable table-like format."""
    if not results:
        print("No results found.")
        return

    header = f"{'rank':>4}  {'score':>10}  {'chunk_index':>11}  filename"
    print(header)
    print("-" * len(header))
    for idx, doc in enumerate(results, start=1):
        score = doc.get("score", 0.0)
        chunk_index = doc.get("chunk_index", "?")
        filename = doc.get("filename", "")
        print(f"{idx:>4}  {score:>10.6f}  {str(chunk_index):>11}  {filename}")

# MongoDB Vector Ingestion System

A modular system for ingesting text files into MongoDB Atlas with vector embeddings for semantic search.

## Project Structure

```
├── main.py                 # Main entry point
├── ingest.py              # Simple CLI script
├── generate_answer.py     # Tool recommendation system
├── ask_tools.py           # Interactive tool finder
├── config.py              # Configuration management
├── embeddings.py          # OpenAI embedding utilities
├── mongodb_utils.py       # MongoDB operations
├── file_utils.py          # File processing utilities
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── .env                  # Environment variables (create this)
└── tool_chunks/          # Your text files directory
    ├── 0.txt
    ├── 1.txt
    └── ...
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file with your configuration:
```bash
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_ORG=your_openai_org_id_optional
OPENAI_PROJECT=your_openai_project_id_optional

# MongoDB Atlas Configuration
MONGODB_URI=mongodb+srv://username:password@cluster.mongodb.net/
DB_NAME=your_database_name
COLLECTION_NAME=your_collection_name

# Embedding Configuration (Optional - defaults provided)
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536
```

## Usage

### Basic Usage
```bash
python main.py --data_dir tool_chunks --query "How can I get NIFTY 50 data?"
```

### Advanced Usage
```bash
python main.py --data_dir tool_chunks --query "options trading tools" --k 10 --overwrite-index --batch-size 32
```

### Simple CLI
```bash
python ingest.py --data_dir tool_chunks --query "Zerodha integration"
```

### Tool Recommendation System
```bash
# Get tool recommendations for a query
python generate_answer.py --query "How can I get NIFTY 50 data?"

# Get more recommendations with detailed info
python generate_answer.py --query "options trading" --k 10 --detailed

# Interactive mode
python ask_tools.py
```

## Command Line Arguments

| Argument | Description | Default | Required |
|----------|-------------|---------|----------|
| `--data_dir` | Directory containing .txt/.md files | `./tool_chunks` | No |
| `--query` | Search query for sample search | - | **Yes** |
| `--k` | Number of top results to return | `5` | No |
| `--overwrite-index` | Drop and recreate vector index | `False` | No |
| `--batch-size` | Batch size for embedding requests | `16` | No |

## How It Works

1. **File Processing**: Each text file is treated as a single chunk (no splitting)
2. **Embedding Generation**: OpenAI embeddings are generated for each file
3. **MongoDB Storage**: Files are stored with their embeddings in MongoDB Atlas
4. **Vector Search**: Atlas Vector Search index enables semantic search
5. **Query Processing**: Your query is embedded and matched against stored vectors

## Module Overview

- **`config.py`**: Handles configuration loading and validation
- **`embeddings.py`**: Manages OpenAI API interactions and embedding generation
- **`mongodb_utils.py`**: Handles MongoDB operations, indexing, and search
- **`file_utils.py`**: Processes text files and creates document batches
- **`main.py`**: Orchestrates the entire ingestion process

## Example Output

```
Found 41 files. Starting ingestion...
Processing files: 100%|████████████| 3/3 [00:30<00:00, 10.00batch/s]
Ingestion complete. Upserted files: 41

Running sample search for: How can I get NIFTY 50 data?

rank    score  chunk_index  filename
----  -------  -----------  --------
   1  0.854321           0  0.txt
   2  0.789123           1  1.txt
   3  0.765432           2  2.txt
   4  0.743210           3  3.txt
   5  0.721098           4  4.txt
```

## Troubleshooting

1. **Import Errors**: Make sure all dependencies are installed with `pip install -r requirements.txt`
2. **Environment Variables**: Verify your `.env` file has all required variables
3. **MongoDB Connection**: Check your MongoDB Atlas URI and network access
4. **OpenAI API**: Ensure your API key is valid and has sufficient credits

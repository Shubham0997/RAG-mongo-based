#!/usr/bin/env python3
"""
chunk_tools_json.py

Purpose:
- Parse tools.json file and create individual chunks for each tool
- Each tool becomes its own searchable unit in the vector database
- Preserves complete tool information including name, description, parameters, endpoint, method, and tags
- Creates metadata for tool-based retrieval

Usage:
    python chunk_tools_json.py --input tools.json --out metadata_tools.json --chunks_dir tool_chunks
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any


def load_tools_json(json_file: Path) -> List[Dict[str, Any]]:
    """
    Load and parse the tools.json file.
    
    Args:
        json_file: Path to the tools.json file
        
    Returns:
        List of tool dictionaries
    """
    print(f"[load_tools_json] Loading tools from: {json_file}")
    
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        tools = data.get("tools", [])
        print(f"[load_tools_json] Found {len(tools)} tools")
        return tools
        
    except FileNotFoundError:
        print(f"❌ Error: File not found: {json_file}")
        raise
    except json.JSONDecodeError as e:
        print(f"❌ Error: Invalid JSON format: {e}")
        raise
    except Exception as e:
        print(f"❌ Error loading tools.json: {e}")
        raise


def create_tool_chunk(tool: Dict[str, Any], chunk_id: int) -> str:
    """
    Create a comprehensive text chunk for a single tool.
    
    Args:
        tool: Tool dictionary from JSON
        chunk_id: Unique identifier for this chunk
        
    Returns:
        Formatted text chunk containing all tool information
    """
    # Extract tool information
    name = tool.get("name", "Unknown Tool")
    description = tool.get("description", "No description available")
    parameters = tool.get("parameters", {})
    endpoint = tool.get("endpoint", "No endpoint")
    method = tool.get("method", "No method")
    tags = tool.get("tags", [])
    
    # Format parameters for readability
    params_text = ""
    if parameters:
        params_text = f"\nParameters:\n{json.dumps(parameters, indent=2)}"
    
    # Format tags
    tags_text = ""
    if tags:
        tags_text = f"\nTags: {', '.join(tags)}"
    
    # Create comprehensive chunk text
    chunk_text = f"""Tool Name: {name}
Description: {description}
Endpoint: {endpoint}
Method: {method}{tags_text}{params_text}

This tool can be used for various queries related to {name.lower().replace('_', ' ')} functionality."""
    
    return chunk_text.strip()


def create_tool_metadata(tool: Dict[str, Any], chunk_id: int, chunks_dir: Path) -> Dict[str, Any]:
    """
    Create metadata entry for a tool chunk.
    
    Args:
        tool: Tool dictionary from JSON
        chunk_id: Unique identifier for this chunk
        chunks_dir: Directory where chunk files are stored
        
    Returns:
        Metadata dictionary for this tool chunk
    """
    return {
        "doc": "tools.json",
        "chunk_id": chunk_id,
        "tool_name": tool.get("name", f"tool_{chunk_id}"),
        "endpoint": tool.get("endpoint", ""),
        "method": tool.get("method", ""),
        "tags": tool.get("tags", []),
        "text_file": f"{chunks_dir.name}/{chunk_id}.txt",
        "chunk_type": "tool",
        "word_count": len(create_tool_chunk(tool, chunk_id).split())
    }


def main(args):
    """
    Main function to process tools.json and create tool-based chunks.
    """
    print("🚀 Starting tools.json chunking process...")
    print("="*60)
    
    # Resolve and validate paths
    input_file = Path(args.input)
    output_meta = Path(args.out)
    chunks_dir = Path(args.chunks_dir)
    
    # Validate input file
    if not input_file.exists():
        print(f"❌ Error: Input file not found: {input_file}")
        return
    
    # Create chunks directory
    chunks_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Created chunks directory: {chunks_dir}")
    
    # Load tools from JSON
    tools = load_tools_json(input_file)
    
    if not tools:
        print("❌ Error: No tools found in the JSON file")
        return
    
    # Process each tool into a chunk
    metadata = []
    print(f"\n📝 Processing {len(tools)} tools into chunks...")
    
    for i, tool in enumerate(tools):
        print(f"🔄 Processing tool {i+1}/{len(tools)}: {tool.get('name', f'tool_{i}')}")
        
        # Create chunk text
        chunk_text = create_tool_chunk(tool, i)
        
        # Save chunk to file
        chunk_file = chunks_dir / f"{i}.txt"
        chunk_file.write_text(chunk_text, encoding="utf-8")
        
        # Create metadata
        meta = create_tool_metadata(tool, i, chunks_dir)
        metadata.append(meta)
    
    # Save metadata
    output_meta.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), 
        encoding="utf-8"
    )
    
    # Print summary
    print("\n📋 Chunking Summary:")
    print("="*60)
    print(f"✅ Tools processed: {len(tools)}")
    print(f"✅ Chunks created: {len(metadata)}")
    print(f"✅ Chunks directory: {chunks_dir}")
    print(f"✅ Metadata file: {output_meta}")
    
    # Show preview of first few tools
    preview_count = min(args.preview, len(tools))
    print(f"\n📖 Preview of first {preview_count} tools:")
    print("-" * 40)
    
    for i in range(preview_count):
        tool = tools[i]
        print(f"\n--- Tool {i}: {tool.get('name', f'tool_{i}')} ---")
        print(f"Endpoint: {tool.get('endpoint', 'N/A')}")
        print(f"Method: {tool.get('method', 'N/A')}")
        print(f"Tags: {', '.join(tool.get('tags', []))}")
        description = tool.get('description', 'No description')
        print(f"Description: {description[:200]}{'...' if len(description) > 200 else ''}")
    
    print(f"\n🎉 Tools chunking completed successfully!")
    print(f"📁 Next step: Use these chunks to build the vector index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chunk tools.json file where each tool becomes its own chunk",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python chunk_tools_json.py --input tools.json --out metadata_tools.json --chunks_dir tool_chunks
  python chunk_tools_json.py --input tools.json --out metadata_tools.json --chunks_dir tool_chunks --preview 5
        """
    )
    
    parser.add_argument(
        "--input", 
        default="tools.json", 
        help="Path to tools.json file (default: tools.json)"
    )
    
    parser.add_argument(
        "--out", 
        default="metadata_tools.json", 
        help="Output metadata JSON path (default: metadata_tools.json)"
    )
    
    parser.add_argument(
        "--chunks_dir", 
        default="tool_chunks", 
        help="Directory to save tool chunk files (default: tool_chunks)"
    )
    
    parser.add_argument(
        "--preview", 
        type=int, 
        default=3, 
        help="Number of tools to preview (default: 3)"
    )
    
    args = parser.parse_args()
    main(args)

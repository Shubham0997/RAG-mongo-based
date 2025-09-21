"""
Generate Answer - Tool Recommendation System

This script takes a user query and returns the top tools that can be used to solve it.
Uses vector search to find the most relevant tools from the MongoDB collection.

Usage:
    python generate_answer.py --query "How can I get NIFTY 50 data?"
    python generate_answer.py --query "options trading" --k 5
"""

import argparse
import sys
from typing import List, Dict, Any

from config import load_config_from_env_and_args
from embeddings import create_openai_client
from mongodb_utils import connect_to_mongodb, run_vector_search, print_results_table
from llm_analyzer import LLMToolAnalyzer, format_llm_analysis


def get_llm_analyzed_recommendations(query: str, k: int = 5, data_dir: str = "./tool_chunks", 
                                    use_llm: bool = True, model: str = "gpt-4o-mini") -> str:
    """
    Get LLM-analyzed tool recommendations based on a user query.
    
    Args:
        query: User's question or query
        k: Number of top tools to retrieve for analysis
        data_dir: Directory containing the tool files (for config)
        use_llm: Whether to use LLM analysis (default: True)
        model: LLM model to use for analysis
        
    Returns:
        Formatted string with LLM analysis and recommendations
    """
    try:
        # Load configuration
        cfg = load_config_from_env_and_args(
            data_dir=data_dir,
            query=query,
            k=k,
            overwrite_index=False,
            batch_size=16
        )
        
        # Initialize OpenAI client
        client = create_openai_client(cfg.openai_api_key, cfg.openai_org, cfg.openai_project)
        
        # Connect to MongoDB
        db, collection = connect_to_mongodb(cfg.mongodb_uri, cfg.db_name, cfg.collection_name)
        
        # Run vector search to find relevant tools
        results = run_vector_search(
            collection=collection,
            model_client=client,
            model_name=cfg.embedding_model,
            query=query,
            k=k,
            expected_dim=cfg.embedding_dim
        )
        
        if not results:
            return "❌ No tools found for your query."
        
        if not use_llm:
            # Return simple format without LLM analysis
            return format_tool_recommendations(results)
        
        # Get detailed tool information for LLM analysis
        tool_details = []
        for tool in results:
            tool_id = tool.get("_id")
            if tool_id:
                tool_doc = collection.find_one({"_id": tool_id}, {"text": 1})
                if tool_doc and tool_doc.get("text"):
                    tool_details.append(tool_doc["text"])
                else:
                    tool_details.append("Tool details not available")
            else:
                tool_details.append("Tool details not available")
        
        # Initialize LLM analyzer
        llm_analyzer = LLMToolAnalyzer(
            openai_api_key=cfg.openai_api_key,
            openai_org=cfg.openai_org,
            openai_project=cfg.openai_project,
            model=model
        )
        
        # Analyze tools with LLM
        analysis = llm_analyzer.analyze_tools(query, results, tool_details)
        
        # Format and return LLM analysis
        return format_llm_analysis(analysis, query)
        
    except Exception as e:
        return f"❌ Error getting LLM-analyzed recommendations: {e}"


def get_tool_recommendations(query: str, k: int = 5, data_dir: str = "./tool_chunks") -> List[Dict[str, Any]]:
    """
    Get tool recommendations based on a user query.
    
    Args:
        query: User's question or query
        k: Number of top tools to return
        data_dir: Directory containing the tool files (for config)
        
    Returns:
        List of tool recommendations with scores and details
    """
    try:
        # Load configuration
        cfg = load_config_from_env_and_args(
            data_dir=data_dir,
            query=query,
            k=k,
            overwrite_index=False,
            batch_size=16
        )
        
        # Initialize OpenAI client
        client = create_openai_client(cfg.openai_api_key, cfg.openai_org, cfg.openai_project)
        
        # Connect to MongoDB
        db, collection = connect_to_mongodb(cfg.mongodb_uri, cfg.db_name, cfg.collection_name)
        
        # Run vector search to find relevant tools
        results = run_vector_search(
            collection=collection,
            model_client=client,
            model_name=cfg.embedding_model,
            query=query,
            k=k,
            expected_dim=cfg.embedding_dim
        )
        
        return results
        
    except Exception as e:
        print(f"Error getting tool recommendations: {e}")
        return []


def format_tool_recommendations(results: List[Dict[str, Any]]) -> str:
    """
    Format tool recommendations into a readable response.
    
    Args:
        results: List of tool search results
        
    Returns:
        Formatted string with tool recommendations
    """
    if not results:
        return "No relevant tools found for your query."
    
    response = f"🔧 **Top {len(results)} Tool Recommendations:**\n\n"
    
    for i, tool in enumerate(results, 1):
        score = tool.get("score", 0.0)
        filename = tool.get("filename", "Unknown")
        
        # Extract tool name from filename (assuming format like "0.txt", "1.txt", etc.)
        tool_id = filename.replace(".txt", "")
        
        response += f"**{i}. Tool {tool_id}** (Relevance: {score:.3f})\n"
        response += f"   📄 File: {filename}\n"
        response += f"   🎯 Score: {score:.3f}\n\n"
    
    response += "💡 **How to use these tools:**\n"
    response += "- Each tool represents a specific API endpoint or functionality\n"
    response += "- Higher scores indicate better relevance to your query\n"
    response += "- Check the tool files for detailed parameters and usage\n"
    
    return response


def get_detailed_tool_info(collection, tool_id: str) -> str:
    """
    Get detailed information about a specific tool.
    
    Args:
        collection: MongoDB collection
        tool_id: ID of the tool to get details for
        
    Returns:
        Detailed tool information
    """
    try:
        tool_doc = collection.find_one({"_id": tool_id}, {"text": 1, "filename": 1})
        if tool_doc and tool_doc.get("text"):
            return tool_doc["text"]
        else:
            return "Tool details not found."
    except Exception as e:
        return f"Error retrieving tool details: {e}"


def main():
    """Main function for the generate answer script."""
    parser = argparse.ArgumentParser(
        description="Get tool recommendations based on a user query"
    )
    parser.add_argument(
        "--query", 
        type=str, 
        required=True, 
        help="Your question or query"
    )
    parser.add_argument(
        "--k", 
        type=int, 
        default=5, 
        help="Number of top tools to return (default: 5)"
    )
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default="./tool_chunks", 
        help="Directory containing tool files (default: ./tool_chunks)"
    )
    parser.add_argument(
        "--detailed", 
        action="store_true", 
        help="Show detailed information for each tool"
    )
    parser.add_argument(
        "--format", 
        choices=["simple", "detailed", "json", "llm"], 
        default="llm",
        help="Output format (default: llm)"
    )
    parser.add_argument(
        "--no-llm", 
        action="store_true", 
        help="Disable LLM analysis and use simple ranking"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default="gpt-4o-mini",
        help="LLM model to use for analysis (default: gpt-4o-mini)"
    )

    args = parser.parse_args()

    print(f"🔍 Searching for tools related to: '{args.query}'\n")
    print("=" * 60)

    # Determine if we should use LLM analysis
    use_llm = not args.no_llm and args.format in ["llm", "detailed"]
    
    if use_llm:
        # Use LLM analysis
        print("🤖 Using LLM analysis for intelligent recommendations...\n")
        result = get_llm_analyzed_recommendations(
            query=args.query,
            k=args.k,
            data_dir=args.data_dir,
            use_llm=True,
            model=args.model
        )
        print(result)
    else:
        # Use traditional vector search
        results = get_tool_recommendations(
            query=args.query,
            k=args.k,
            data_dir=args.data_dir
        )

        if not results:
            print("❌ No tools found. Make sure:")
            print("   - MongoDB is running and accessible")
            print("   - Vector index is created")
            print("   - Tool files are ingested")
            sys.exit(1)

        # Display results based on format
        if args.format == "json":
            import json
            print(json.dumps(results, indent=2))
        elif args.format == "detailed":
            print(format_tool_recommendations(results))
            print("\n" + "=" * 60)
            print("📋 **Detailed Tool Information:**\n")
            
            # Connect to MongoDB for detailed info
            try:
                cfg = load_config_from_env_and_args(
                    data_dir=args.data_dir,
                    query=args.query,
                    k=args.k,
                    overwrite_index=False,
                    batch_size=16
                )
                db, collection = connect_to_mongodb(cfg.mongodb_uri, cfg.db_name, cfg.collection_name)
                
                for i, tool in enumerate(results, 1):
                    tool_id = tool.get("_id")
                    print(f"**Tool {i} Details:**")
                    print("-" * 40)
                    if tool_id:
                        details = get_detailed_tool_info(collection, tool_id)
                        print(details)
                    print("\n")
            except Exception as e:
                print(f"Error getting detailed information: {e}")
        else:  # simple format
            print(format_tool_recommendations(results))

    print("=" * 60)
    if use_llm:
        print("✅ LLM analysis complete!")
    else:
        print(f"✅ Found {len(results)} relevant tools for your query!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

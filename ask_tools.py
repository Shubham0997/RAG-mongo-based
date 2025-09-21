#!/usr/bin/env python3
"""
Interactive Tool Recommendation System

Simple interactive script to ask questions and get tool recommendations.

Usage:
    python ask_tools.py
"""

import sys
from generate_answer import get_llm_analyzed_recommendations, get_tool_recommendations, format_tool_recommendations


def interactive_mode():
    """Run the interactive tool recommendation system."""
    print("🤖 Interactive Tool Recommendation System")
    print("=" * 50)
    print("Ask me about tools and I'll recommend the best ones for your query!")
    print("Type 'quit' or 'exit' to stop.\n")
    
    while True:
        try:
            # Get user input
            query = input("❓ What would you like to know? ").strip()
            
            # Check for exit commands
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not query:
                print("Please enter a question.")
                continue
            
            print(f"\n🔍 Searching for tools related to: '{query}'")
            print("-" * 50)
            
            # Get LLM-analyzed recommendations
            result = get_llm_analyzed_recommendations(query, k=5, use_llm=True)
            
            if "❌" in result:
                print(result)
                continue
            
            # Display results
            print(result)
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            continue


if __name__ == "__main__":
    interactive_mode()

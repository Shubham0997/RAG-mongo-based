"""
LLM Analyzer for Tool Recommendation

This module uses an LLM to analyze retrieved tools and provide intelligent recommendations.
It takes the vector search results and uses an LLM to determine the most relevant tool(s).
"""

import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from embeddings import create_openai_client


@dataclass
class ToolAnalysis:
    """Result of LLM analysis of tools."""
    most_relevant_tool: Dict[str, Any]
    confidence_score: float
    reasoning: str
    alternative_tools: List[Dict[str, Any]]
    usage_instructions: str


class LLMToolAnalyzer:
    """LLM-based tool analyzer for intelligent recommendations."""
    
    def __init__(self, openai_api_key: str, openai_org: Optional[str] = None, 
                 openai_project: Optional[str] = None, model: str = "gpt-4o-mini"):
        """Initialize the LLM analyzer."""
        self.client = create_openai_client(openai_api_key, openai_org, openai_project)
        self.model = model
    
    def analyze_tools(self, query: str, retrieved_tools: List[Dict[str, Any]], 
                     tool_details: List[str]) -> ToolAnalysis:
        """
        Analyze retrieved tools using LLM to find the most relevant one.
        
        Args:
            query: User's original query
            retrieved_tools: Tools from vector search
            tool_details: Detailed information about each tool
            
        Returns:
            ToolAnalysis with LLM's recommendation
        """
        
        # Prepare context for LLM
        context = self._prepare_context(query, retrieved_tools, tool_details)
        
        # Print RAG retrieved data for debugging
        print("\n" + "="*60)
        print("🔍 RAG RETRIEVED DATA:")
        print("="*60)
        print(f"Query: {query}")
        print(f"Number of retrieved tools: {len(retrieved_tools)}")
        print("\nRetrieved Tools:")
        for i, tool in enumerate(retrieved_tools, 1):
            print(f"  {i}. {tool.get('filename', 'Unknown')} (Score: {tool.get('score', 0):.3f})")
            print(f"     ID: {tool.get('_id', 'Unknown')}")
        
        print("\nTool Details:")
        for i, detail in enumerate(tool_details, 1):
            print(f"  Tool {i} Details:")
            print(f"  {detail[:200]}{'...' if len(detail) > 200 else ''}")
            print()
        
        print("="*60)
        print("🤖 Sending to LLM for analysis...")
        print("="*60)
        
        # Show the full context being sent to LLM
        print("\n📋 FULL CONTEXT SENT TO LLM:")
        print("-" * 40)
        print(context[:1000] + "..." if len(context) > 1000 else context)
        print("-" * 40)
        
        # Create the prompt for LLM analysis
        prompt = self._create_analysis_prompt(query, context)
        
        # Show the LLM prompt
        print("\n📝 LLM PROMPT:")
        print("-" * 40)
        print(prompt[:1500] + "..." if len(prompt) > 1500 else prompt)
        print("-" * 40)
        print()
        
        try:
            # Validate inputs
            if not retrieved_tools:
                print("Debug: No retrieved tools available")
                return self._fallback_analysis(retrieved_tools, query)
            
            print(f"Debug: Analyzing {len(retrieved_tools)} tools")
            
            # Get LLM response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert API tool analyst. Your job is to analyze retrieved tools and recommend the most relevant one for a user's query. Be precise and provide clear reasoning."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                temperature=0.1,  # Low temperature for consistent analysis
                max_tokens=1000
            )
            
            # Parse LLM response
            llm_response = response.choices[0].message.content
            print(f"\n🤖 LLM RESPONSE:")
            print("-" * 40)
            print(llm_response)
            print("-" * 40)
            
            analysis = self._parse_llm_response(llm_response)
            print(f"\nDebug: Parsed LLM analysis result: {analysis}")
            
            # Find the most relevant tool based on LLM analysis
            most_relevant = self._find_most_relevant_tool(retrieved_tools, analysis)
            print(f"Debug: Most relevant tool: {most_relevant}")
            
            # Ensure most_relevant is a dictionary
            if not isinstance(most_relevant, dict):
                most_relevant = retrieved_tools[0] if retrieved_tools else {}
            
            # Convert alternative indices to tool dictionaries
            alternative_tools = []
            alternatives = analysis.get("alternatives", [])
            for alt_idx in alternatives:
                if isinstance(alt_idx, int) and 0 <= alt_idx - 1 < len(retrieved_tools):
                    alternative_tools.append(retrieved_tools[alt_idx - 1])
                elif isinstance(alt_idx, dict):
                    alternative_tools.append(alt_idx)
            
            return ToolAnalysis(
                most_relevant_tool=most_relevant,
                confidence_score=analysis.get("confidence", 0.8),
                reasoning=analysis.get("reasoning", "Tool selected based on relevance analysis"),
                alternative_tools=alternative_tools,
                usage_instructions=analysis.get("usage_instructions", "Use the recommended tool with the provided parameters")
            )
            
        except Exception as e:
            print(f"LLM analysis error: {e}")  # Debug output
            # Fallback to simple ranking if LLM fails
            return self._fallback_analysis(retrieved_tools, query)
    
    def _prepare_context(self, query: str, retrieved_tools: List[Dict[str, Any]], 
                        tool_details: List[str]) -> str:
        """Prepare context information for LLM analysis."""
        context = f"User Query: {query}\n\n"
        context += "Retrieved Tools:\n"
        
        for i, (tool, details) in enumerate(zip(retrieved_tools, tool_details)):
            context += f"\n--- Tool {i+1} ---\n"
            context += f"Score: {tool.get('score', 0):.3f}\n"
            context += f"File: {tool.get('filename', 'Unknown')}\n"
            context += f"Details:\n{details}\n"
        
        return context
    
    def _create_analysis_prompt(self, query: str, context: str) -> str:
        """Create the prompt for LLM analysis."""
        return f"""
Please analyze the following tools retrieved for the user query and provide your recommendation.

{context}

Please respond with a JSON object containing:
1. "most_relevant": The index (1-based) of the most relevant tool
2. "confidence": A confidence score from 0.0 to 1.0
3. "reasoning": Brief explanation of why this tool is most relevant
4. "alternatives": List of alternative tool indices (1-based) that could also work
5. "usage_instructions": Specific instructions on how to use the recommended tool

Example response:
{{
    "most_relevant": 1,
    "confidence": 0.9,
    "reasoning": "This tool directly provides NIFTY 50 index data which matches the user's request",
    "alternatives": [2, 3],
    "usage_instructions": "Use the get_index_details endpoint with indexSymbol='NIFTY 50' to get current index data"
}}

Respond only with valid JSON:
"""
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM response and extract analysis."""
        try:
            # Clean the response to extract JSON
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.endswith("```"):
                response = response[:-3]
            
            return json.loads(response)
        except (json.JSONDecodeError, KeyError) as e:
            # Return default analysis if parsing fails
            return {
                "most_relevant": 1,
                "confidence": 0.5,
                "reasoning": "Unable to parse LLM response, using first tool",
                "alternatives": [],
                "usage_instructions": "Use the recommended tool as provided"
            }
    
    def _find_most_relevant_tool(self, retrieved_tools: List[Dict[str, Any]], 
                                analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Find the most relevant tool based on LLM analysis."""
        most_relevant_idx = analysis.get("most_relevant", 1) - 1  # Convert to 0-based index
        
        if 0 <= most_relevant_idx < len(retrieved_tools):
            return retrieved_tools[most_relevant_idx]
        elif retrieved_tools:
            return retrieved_tools[0]  # Fallback to first tool
        else:
            return {}  # Return empty dict if no tools available
    
    def _fallback_analysis(self, retrieved_tools: List[Dict[str, Any]], query: str) -> ToolAnalysis:
        """Fallback analysis when LLM fails."""
        return ToolAnalysis(
            most_relevant_tool=retrieved_tools[0] if retrieved_tools else {},
            confidence_score=0.5,
            reasoning="LLM analysis unavailable, using highest scored tool",
            alternative_tools=retrieved_tools[1:3] if len(retrieved_tools) > 1 else [],
            usage_instructions="Use the recommended tool with appropriate parameters"
        )


def format_llm_analysis(analysis: ToolAnalysis, query: str) -> str:
    """Format LLM analysis into a readable response."""
    if not analysis.most_relevant_tool or not isinstance(analysis.most_relevant_tool, dict):
        return "❌ No tools found for your query."
    
    response = f"🤖 **LLM Analysis for: '{query}'**\n\n"
    response += f"🎯 **Most Relevant Tool:**\n"
    response += f"   📄 File: {analysis.most_relevant_tool.get('filename', 'Unknown')}\n"
    response += f"   📊 Score: {analysis.most_relevant_tool.get('score', 0):.3f}\n"
    response += f"   🎯 Confidence: {analysis.confidence_score:.2f}\n\n"
    
    response += f"💭 **Reasoning:**\n"
    response += f"   {analysis.reasoning}\n\n"
    
    response += f"📋 **Usage Instructions:**\n"
    response += f"   {analysis.usage_instructions}\n\n"
    
    if analysis.alternative_tools:
        response += f"🔄 **Alternative Tools:**\n"
        for i, tool in enumerate(analysis.alternative_tools, 1):
            if isinstance(tool, dict):
                response += f"   {i}. {tool.get('filename', 'Unknown')} (Score: {tool.get('score', 0):.3f})\n"
            else:
                response += f"   {i}. Tool {tool}\n"
        response += "\n"
    
    return response

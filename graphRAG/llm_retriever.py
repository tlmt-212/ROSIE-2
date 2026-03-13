"""
LLM-Only Baseline Retriever
Uses pure LLM prompting to predict next action sequences without graph structure.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional
import openai
import os
import json
import re
from datetime import datetime
from eval import *
from dotenv import load_dotenv
load_dotenv()

@dataclass
class QueryResult:
    """Represents a query result with path and scoring"""
    path: List[str]
    score: float
    routines: List[str]
    explanation: str
    context: Optional[str] = None


class LLMBaselineRetriever:
    """
    Baseline retriever using pure LLM prompting.
    No graph structure - relies entirely on LLM's knowledge of typical routines.
    """
    
    def __init__(self, graph_data: Dict = None, model: str = "gpt-3.5-turbo"):
        """
        Initialize LLM-based retriever.
        
        Args:
            graph_data: Optional graph data (used only to extract available activities)
            model: OpenAI model to use
        """
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        self.model = model
        self.graph_data = graph_data
        
        # Extract available activities if graph provided (for validation)
        self.available_activities = set()
        if graph_data and 'activity_nodes' in graph_data:
            self.available_activities = set(graph_data['activity_nodes'].keys())
    
    def _extract_routine_context(self, query: str) -> str:
        """
        Extract routine context from query using LLM.
        
        Args:
            query: User query
            
        Returns:
            Routine context (e.g., "Morning Weekday")
        """
        prompt = f"""Analyze this query and determine the routine context.

        Query: "{query}"

        Determine:
        1. Time of day: Morning (5am-12pm), Afternoon (12pm-5pm), Evening (5pm-9pm), or Night (9pm-5am)
        2. Day type: Weekday or Weekend

        Respond ONLY with the format: "[Time] [DayType]" (e.g., "Morning Weekday", "Evening Weekend")
        If unclear, make your best guess based on context clues.

        Context:"""

        try:
            response = self.openai_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that analyzes routine contexts."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=20,
                temperature=0.3
            )
            
            context = response.choices[0].message.content.strip()
            
            # Validate format
            valid_times = ['Morning', 'Afternoon', 'Evening', 'Night']
            valid_days = ['Weekday', 'Weekend']
            
            parts = context.split()
            if len(parts) == 2 and parts[0] in valid_times and parts[1] in valid_days:
                return context
            else:
                # Default fallback
                return "Morning Weekday"
                
        except Exception as e:
            print(f"Error extracting context: {e}")
            return "Morning Weekday"
    
    def _generate_sequences_with_llm(self, query: str, context: str, top_k: int, depth: int) -> List[Dict]:
        """
        Generate next action sequences using LLM.
        
        Args:
            query: User query
            context: Routine context
            top_k: Number of sequences to generate
            depth: Length of each sequence
            
        Returns:
            List of dictionaries with 'path' and 'explanation'
        """
        # Build context about available activities if graph provided
        activities_hint = ""
        if self.available_activities:
            activities_list = ", ".join(sorted(list(self.available_activities))[:30])  # Limit to avoid token overflow
            activities_hint = f"\n\nCommon activities in the dataset: {activities_list}"
        
        prompt = f"""You are an expert in daily routines and habit prediction. Based on the user's query and routine context, predict the most likely sequence of activities they will perform next.

        Query: "{query}"
        Context: {context}
        {activities_hint}

        Generate {top_k} different possible activity sequences, each with exactly {depth} activities.

        Requirements:
        - Each sequence should be realistic and logical for the given context
        - Activities should follow a natural progression
        - Consider the time of day and whether it's a weekday or weekend
        - Each sequence should be different from the others
        - Use clear, specific activity names (e.g., "Brushing Teeth", "Making Coffee", "Checking Phone")

        Respond ONLY with a JSON array in this exact format:
        [
        {{
            "sequence": ["Activity 1", "Activity 2", "Activity 3"],
            "explanation": "Brief explanation of why this sequence makes sense"
        }},
        ...
        ]

        Do not include any text before or after the JSON array."""

        try:
            response = self.openai_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that predicts daily routine sequences. Always respond with valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.7
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract JSON from response (sometimes LLM adds markdown code blocks)
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                content = json_match.group(0)
            
            sequences = json.loads(content)
            
            # Validate and ensure we have the right structure
            validated_sequences = []
            for seq in sequences[:top_k]:
                if isinstance(seq, dict) and 'sequence' in seq and 'explanation' in seq:
                    # Ensure exactly 'depth' activities
                    if len(seq['sequence']) < depth:
                        # Pad if too short
                        while len(seq['sequence']) < depth:
                            seq['sequence'].append(seq['sequence'][-1] + " (continued)")
                    elif len(seq['sequence']) > depth:
                        # Truncate if too long
                        seq['sequence'] = seq['sequence'][:depth]
                    
                    validated_sequences.append(seq)
            
            return validated_sequences if validated_sequences else self._get_fallback_sequences(depth)
            
        except Exception as e:
            print(f"Error generating sequences with LLM: {e}")
            return self._get_fallback_sequences(depth)
    
    def _get_fallback_sequences(self, depth: int) -> List[Dict]:
        """
        Provide fallback sequences if LLM fails.
        
        Args:
            depth: Length of sequences
            
        Returns:
            List of fallback sequence dictionaries
        """
        fallback = [
            {
                "sequence": ["Wake Up", "Brushing Teeth", "Showering", "Getting Dressed", "Making Coffee"][:depth],
                "explanation": "Standard morning routine"
            },
            {
                "sequence": ["Wake Up", "Checking Phone", "Stretching", "Making Coffee", "Planning Day"][:depth],
                "explanation": "Alternative morning routine with phone check"
            },
            {
                "sequence": ["Wake Up", "Bathroom", "Drinking Water", "Light Exercise", "Breakfast"][:depth],
                "explanation": "Health-focused morning routine"
            }
        ]
        return fallback
    
    def query(self, query_text: str, top_k: int = 3, depth: int = 3) -> List[QueryResult]:
        """
        Main query method to retrieve next action sequences using pure LLM.
        
        Args:
            query_text: User's query string
            top_k: Number of sequence paths to return
            depth: Length of each sequence path
            
        Returns:
            List of QueryResult objects
        """
        # Extract routine context
        context = self._extract_routine_context(query_text)
        
        # Generate sequences with LLM
        sequences = self._generate_sequences_with_llm(query_text, context, top_k, depth)
        
        # Convert to QueryResult objects
        results = []
        for i, seq_data in enumerate(sequences):
            results.append(QueryResult(
                path=seq_data['sequence'],
                score=1.0 / (i + 1),  # Simple ranking score
                routines=[],
                explanation=seq_data['explanation'],
                context=context
            ))
        
        return results


# Example usage
if __name__ == "__main__":

    with open('knowledge_graph.json', 'r') as f:
        graph_data = json.load(f)
    
    retriever_with_graph = LLMBaselineRetriever(graph_data=graph_data)
    
    # Test query
    results = retriever_with_graph.query(
        "Good morning, I just woke up",
        top_k=3,
        depth=4
    )
    
    print("LLM-Based Retrieval Results:\n")
    for i, result in enumerate(results, 1):
        print(f"Sequence {i}:")
        print(f"  Path: {' → '.join(result.path)}")
        print(f"  Context: {result.context}")
        print(f"  Explanation: {result.explanation}\n")

    with open('../datasetEvaluateGraph/evaluation_dataset.json', 'r') as f:
        eval_data = json.load(f)

    for query in eval_data:
        predictions = retriever_with_graph.query(
            query['query_text'], 
            top_k=5,
            depth=3        
        )
        query['predictions'] = predictions
        print("Compare", query['predictions'], query['ground_truth'])

    results = evaluate_ToG_retriever(eval_data, top_k=5, max_depth=3)

    print("\nEvaluation Results:")
    for metric, stats in results.items():
        print(f"{metric}: Mean = {stats['mean']:.4f}, Std = {stats['std']:.4f}")
"""
Simple Frequency Baseline Retriever
Uses a Markov chain with global transition frequencies to predict next action sequences.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import numpy as np
import re
from eval import *
import json


@dataclass
class QueryResult:
    """Represents a query result with path and scoring"""
    path: List[str]
    score: float
    routines: List[str]
    explanation: str
    context: Optional[str] = None


class FrequencyBaselineRetriever:
    """
    Baseline retriever using simple frequency-based Markov chain.
    Tracks global transition probabilities and predicts top-K sequences.
    """
    
    def __init__(self, graph_data: Dict):
        """
        Initialize retriever with graph data.
        
        Args:
            graph_data: The exported graph from GraphRAGBuilder
        """
        self.graph_data = graph_data
        self.activity_nodes = graph_data['activity_nodes']
        self.edges = graph_data['edges']
        
        # Build transition matrix
        self.transition_matrix = self._build_transition_matrix()
        
    def _build_transition_matrix(self) -> Dict[str, Dict[str, float]]:
        """
        Build a transition probability matrix from edges.
        
        Returns:
            Dict mapping from_activity -> {to_activity: probability}
        """
        matrix = defaultdict(dict)
        
        for edge_key, edge_data in self.edges.items():
            from_activity = edge_data['from_activity']
            to_activity = edge_data['to_activity']
            weight = edge_data['weight_global']
            
            matrix[from_activity][to_activity] = weight
            
        return dict(matrix)
    
    def _extract_activity_from_query(self, query: str) -> str:
        """
        Simple rule-based activity extraction from query.
        Looks for activity names in the query text.
        
        Args:
            query: User query string
            
        Returns:
            Extracted activity name or "Wake Up" as default
        """
        query_lower = query.lower()
        
        # Check for common wake up phrases
        wake_patterns = ['wake up', 'woke up', 'just woke', 'good morning', 'morning']
        for pattern in wake_patterns:
            if pattern in query_lower:
                return 'Wake Up'
        
        # Check for other common activities
        activity_keywords = {
            'breakfast': 'Cook Breakfast',
            'eat': 'Eating',
            'brush': 'Brushing Teeth',
            'shower': 'Showering',
            'exercise': 'Exercising',
            'work': 'Working',
            'coffee': 'Making Coffee',
            'dress': 'Getting Dressed',
            'phone': 'Checking Phone'
        }
        
        for keyword, activity in activity_keywords.items():
            if keyword in query_lower:
                # Check if this activity exists in our graph
                if activity in self.activity_nodes:
                    return activity
        
        # Try to match any activity name directly
        for activity_name in self.activity_nodes.keys():
            if activity_name.lower() in query_lower:
                return activity_name
        
        # Default fallback
        return 'Wake Up' if 'Wake Up' in self.activity_nodes else list(self.activity_nodes.keys())[0]
    
    def _predict_next_sequences(self, start_activity: str, depth: int, top_k: int) -> List[List[str]]:
        """
        Predict top-K next sequences using beam search on transition probabilities.
        
        Args:
            start_activity: Starting activity
            depth: Length of sequence to generate
            top_k: Number of sequences to return
            
        Returns:
            List of sequences, each sequence is a list of activities
        """
        # Initialize beam with start activity
        beam = [([start_activity], 1.0)]  # (path, cumulative_probability)
        
        for _ in range(depth):
            candidates = []
            
            for path, prob in beam:
                current_activity = path[-1]
                
                # Get possible next activities
                if current_activity in self.transition_matrix:
                    next_activities = self.transition_matrix[current_activity]
                    
                    for next_activity, transition_prob in next_activities.items():
                        new_path = path + [next_activity]
                        new_prob = prob * transition_prob
                        candidates.append((new_path, new_prob))
                else:
                    # Dead end - keep the path as is with diminishing probability
                    candidates.append((path, prob * 0.1))
            
            # Select top-K candidates for next iteration
            if candidates:
                candidates.sort(key=lambda x: x[1], reverse=True)
                beam = candidates[:top_k * 2]  # Keep more candidates during search
            else:
                break
        
        # Sort final beam and return top-K
        beam.sort(key=lambda x: x[1], reverse=True)
        return [path for path, _ in beam[:top_k]]
    
    def query(self, query_text: str, start_activity: str = "None", top_k: int = 3, depth: int = 3) -> List[QueryResult]:
        """
        Main query method to retrieve next action sequences.
        
        Args:
            query_text: User's query string
            top_k: Number of sequence paths to return
            depth: Length of each sequence path
            
        Returns:
            List of QueryResult objects
        """
        # Extract starting activity
        # start_activity = self._extract_activity_from_query(query_text)
        
        # Check if activity exists in graph
        if start_activity not in self.activity_nodes:
            # Try to find closest match
            closest = self._find_closest_activity(start_activity)
            if closest:
                start_activity = closest
            else:
                return [QueryResult(
                    path=[],
                    score=0.0,
                    routines=[],
                    explanation=f"Could not find activity matching query: {query_text}",
                    context=None
                )]
        
        # Predict next sequences
        sequences = self._predict_next_sequences(start_activity, depth, top_k)
        
        # Convert to QueryResult objects
        results = []
        for i, seq in enumerate(sequences):
            results.append(QueryResult(
                path=seq,
                score=1.0 / (i + 1),  # Simple ranking score
                routines=[],
                explanation=f"Frequency-based sequence #{i+1} starting from '{start_activity}'",
                context=None
            ))
        
        return results
    
    def _find_closest_activity(self, activity_name: str) -> Optional[str]:
        """
        Find closest matching activity name using simple string matching.
        
        Args:
            activity_name: Activity to match
            
        Returns:
            Closest matching activity or None
        """
        activity_lower = activity_name.lower()
        
        # Exact match (case insensitive)
        for name in self.activity_nodes.keys():
            if name.lower() == activity_lower:
                return name
        
        # Partial match
        for name in self.activity_nodes.keys():
            if activity_lower in name.lower() or name.lower() in activity_lower:
                return name
        
        return None


# Example usage
if __name__ == "__main__":
    with open('knowledge_graph.json', 'r') as f:
            graph_data = json.load(f)
    
    retriever = FrequencyBaselineRetriever(graph_data)
    results = retriever.query("Good morning, I just woke up", start_activity = "wake up", top_k=3, depth=3)

    for result in results:
        print(f"Path: {' → '.join(result.path)}")
        print(f"Explanation: {result.explanation}\n")

    with open('../datasetEvaluateGraph/evaluation_dataset.json', 'r') as f:
        eval_data = json.load(f)

    for query in eval_data:
        predictions = retriever.query(
            query['query_text'], 
            start_activity=query['start_action'],
            top_k=5,
            depth=3        
        )
        query['predictions'] = predictions
        print("Compare", query['predictions'], query['ground_truth'])

    results = evaluate_ToG_retriever(eval_data, top_k=3, max_depth=3)

    print("\nEvaluation Results:")
    for metric, stats in results.items():
        print(f"{metric}: Mean = {stats['mean']:.4f}, Std = {stats['std']:.4f}")
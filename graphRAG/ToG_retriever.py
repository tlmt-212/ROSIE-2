import json
import random
import re
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import argparse
from tqdm import tqdm
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import openai
import os
from eval import *
from dotenv import load_dotenv
load_dotenv()

@dataclass
class QueryResult:
    path: List[str]
    score: float
    routines: List[str]
    explanation: str
    context: Optional[str] = None

class RoutineGraphClient:
    """Client for interacting with routine graph data"""
    
    def __init__(self, graph_data: Dict):
        self.graph = graph_data
        self.activity_nodes = graph_data.get("activity_nodes", {})
        self.routine_nodes = graph_data.get("routine_nodes", {})
        self.edges = graph_data.get("edges", {})
        
    def get_activity_info(self, activity_name: str) -> Dict:
        """Get information about a specific activity"""
        return self.activity_nodes.get(activity_name, {})
    
    def get_activity_relations(self, activity_name: str) -> Dict[str, List]:
        """Get all relations (outgoing and incoming edges) for an activity"""
        outgoing = []
        incoming = []
        
        for edge_key, edge_data in self.edges.items():
            if edge_data["from_activity"].lower() == activity_name.lower():
                outgoing.append({
                    "relation": "leads_to",
                    "target": edge_data["to_activity"],
                    "weight": edge_data["weight_global"],
                    "routines": list(edge_data["weight_by_routine"].keys())
                })
        
        return {"outgoing": outgoing, "incoming": incoming}

class RoutineToGRetriever:
    """ToG-based retriever adapted for routine graphs"""
    
    def __init__(self, graph_client: RoutineGraphClient, args):
        self.graph_client = graph_client
        self.args = args
        
    def transform_relation(self, relation: str) -> str:
        """Transform relation names to be more readable"""
        return relation.replace("_", " ").replace("routine.", "")
    
    def construct_relation_prune_prompt(self, query: str, activity_name: str, relations: List[str]) -> str:
        """Construct prompt for LLM to prune relations"""
        prompt = f"""Given the user query about routine planning, select the top {self.args.width} most relevant relations for the activity '{activity_name}' that could help determine the next sequence of actions.
            Query: {query}
            Current Activity: {activity_name}
            Available Relations:
            """
        for i, rel in enumerate(relations, 1):
            prompt += f"{i}. {rel}\n"
        
        prompt += f"\nSelect the top {self.args.width} most relevant relations based on the weight and assign scores (0.0-1.0). Format as: {{relation_name (Score: X.X)}}\nA: "
        print("DEBUG prompt", prompt)
        return prompt
    
    def clean_relation_scores(self, llm_output: str, activity_name: str, available_relations: List[Dict]) -> List[Dict]:
        """Parse LLM output to extract relations with scores"""
        # print(f"DEBUG: LLM output to parse: {llm_output}")
        # print(f"DEBUG: Available relations: {[rel['relation'] for rel in available_relations]}")
        
        relations = []
        
        # Multiple regex patterns to handle different LLM response formats
        patterns = [
            r"{\s*([^()]+)\s+\(Score:\s+([0-9.]+)\)}",  # {relation_name (Score: 0.8)}
            r"([^:\n]+):\s*([0-9.]+)",                   # relation_name: 0.8
            r"([^-\n]+)\s*-\s*Score:\s*([0-9.]+)",       # relation_name - Score: 0.8
            r"([^(]+)\(Score:\s*([0-9.]+)\)",            # relation_name (Score: 0.8)
            r"(\d+\.\s*)?([^:\n]+):\s*([0-9.]+)",        # 1. relation_name: 0.8
        ]
        
        # Try each pattern
        for pattern_idx, pattern in enumerate(patterns):
            # print(f"DEBUG: Trying pattern {pattern_idx}: {pattern}")
            
            for match in re.finditer(pattern, llm_output, re.IGNORECASE):
                if len(match.groups()) == 2:
                    relation_name = match.group(1).strip()
                    score = float(match.group(2))
                elif len(match.groups()) == 3 and pattern_idx == 4:  # For numbered lists
                    relation_name = match.group(2).strip()
                    score = float(match.group(3))
                else:
                    continue
                
                # Clean up relation name
                relation_name = relation_name.strip('{}()').strip()
                # print(f"DEBUG: Extracted relation: '{relation_name}' with score: {score}")
                
                # Find matching relation from available relations with more flexible matching
                matched = False
                for rel_data in available_relations:
                    rel_key = rel_data["relation"].lower()
                    relation_name_clean = relation_name.lower()
                    
                    # Try different matching strategies
                    if (relation_name_clean in rel_key or 
                        rel_key in relation_name_clean or
                        self._fuzzy_match_relations(relation_name_clean, rel_key)):
                        
                        relations.append({
                            "activity": activity_name,
                            "relation": rel_data["relation"],
                            "score": score,
                            "direction": rel_data.get("direction", "outgoing"),
                            "targets": rel_data.get("targets", []),
                            "weight": rel_data.get("weight", 1.0),
                            "routines": rel_data.get("routines", [])
                        })
                        matched = True
                        # print(f"DEBUG: Matched '{relation_name}' to '{rel_data['relation']}'")
                        break
                
                if not matched:
                    print(f"DEBUG: Could not match '{relation_name}' to any available relation")
            
            if relations:  # If we found matches with this pattern, stop trying others
                break
        
        # Fallback: if no matches found, return top available relations with default scores
        if not relations and available_relations:
            # print("DEBUG: No matches found, using fallback with default scores")
            max_relations = min(self.args.width, len(available_relations))
            for i, rel_data in enumerate(available_relations[:max_relations]):
                relations.append({
                    "activity": activity_name,
                    "relation": rel_data["relation"],
                    "score": 0.8 - (i * 0.1),  # Decreasing scores
                    "direction": rel_data.get("direction", "outgoing"),
                    "targets": rel_data.get("targets", []),
                    "weight": rel_data.get("weight", 1.0),
                    "routines": rel_data.get("routines", [])
                })
            # print(f"DEBUG: Using fallback, returning {len(relations)} relations")
        
        # print(f"DEBUG: Final parsed relations: {len(relations)}")
        return relations
    
    def _fuzzy_match_relations(self, relation1: str, relation2: str) -> bool:
        """Fuzzy matching for relation names"""
        # Remove common words and check for key terms
        common_words = {'leads', 'to', 'preceded', 'by', 'part', 'of', 'routine'}
        
        words1 = set(relation1.split()) - common_words
        words2 = set(relation2.split()) - common_words
        
        # Check if they share significant words
        if words1 and words2:
            overlap = len(words1.intersection(words2)) / len(words1.union(words2))
            return overlap > 0.5
        
        return False
    
    def activity_relation_search_prune(self, activity_name: str, query: str, prev_relations: List[str]) -> List[Dict]:
        """Search and prune relations for a given activity"""
        relations_data = self.graph_client.get_activity_relations(activity_name)
        # Prepare available relations
        available_relations = []
        
        # Add outgoing relations (what this activity leads to)
        for rel in relations_data["outgoing"]:
            rel_name = f"leads_to ({rel['target']})"
            if rel_name not in prev_relations:
                available_relations.append({
                    "relation": rel_name,
                    "direction": "outgoing",
                    "targets": [rel["target"]],
                    "weight": rel["weight"],
                    "routines": rel["routines"]
                })
        
        # Add incoming relations (what leads to this activity)
        for rel in relations_data["incoming"]:
            rel_name = f"preceded_by ({rel['target']})"
            if rel_name not in prev_relations:
                available_relations.append({
                    "relation": rel_name,
                    "direction": "incoming", 
                    "targets": [rel["target"]],
                    "weight": rel["weight"],
                    "routines": rel["routines"]
                })
        
        # Add routine membership relations
        for routine_name, routine_data in self.graph_client.routine_nodes.items():
            if activity_name in routine_data.get("activity_nodes", []):
                rel_name = f"part_of_routine ({routine_name})"
                if rel_name not in prev_relations:
                    available_relations.append({
                        "relation": rel_name,
                        "direction": "routine",
                        "targets": routine_data["activity_nodes"],
                        "weight": 1.0,
                        "routines": [routine_name]
                    })
        # print(f"Available relations for '{activity_name}': {available_relations[:1]}")
        if not available_relations:
            return []
        
        # Create prompt and get LLM response
        relation_names = [f"{rel['relation']} (weight={rel['weight']})" for rel in available_relations]
        prompt = self.construct_relation_prune_prompt(query, activity_name, relation_names)
        # TODO: Replace with actual LLM call
        llm_response = self.mock_llm_response(prompt)
        # print("Response: ", llm_response)
        # print("clean:", self.clean_relation_scores(llm_response, activity_name, available_relations))
        return self.clean_relation_scores(llm_response, activity_name, available_relations)
    
    def mock_llm_response(self, prompt: str) -> str:
        """Mock LLM response for testing - replace with actual LLM call"""
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        if not self.openai_client:
            print("OpenAI client not initialized. Please set the OPENAI_API_KEY environment variable.")
            return ""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": f"You are a helpful assistant."},
                    {"role": "user", "content": f"{prompt}"}
                ],
                max_tokens=800,
                temperature=0.1,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            return ""
    
    def activity_search(self, relation_data: Dict) -> Tuple[List[str], List[str]]:
        """Search for activities based on relation"""
        if relation_data["direction"] == "routine":
            # Return activities in the routine
            return relation_data["targets"], relation_data["targets"]
        else:
            # Return target activities
            targets = relation_data["targets"]
            return targets, targets
    
    def score_activity_candidates(self, query: str, candidates: List[str], base_score: float, relation: str) -> List[float]:
        """Score activity candidates using LLM"""
        if len(candidates) <= 1:
            return [base_score] * len(candidates)
        
        prompt = f"""Given the query about routine planning and the relation, score how relevant each activity candidate is for the next action sequence.

        Query: {query}
        Relation: {relation}
        Candidates: {', '.join(candidates)}

        Provide scores (0.0-1.0) for each candidate separated by commas. Only provide the scores, nothing else.
        Score: """
        
        # TODO: Replace with actual LLM call
        llm_response = self.mock_score_response(prompt)
        
        try:
            scores = [float(x.strip()) for x in llm_response.split(',')]
            return [score * base_score for score in scores]
        except:
            # Fallback to equal scores
            return [base_score / len(candidates)] * len(candidates)
    
    def mock_score_response(self, prompt) -> str:
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        if not self.openai_client:
            print("OpenAI client not initialized. Please set the OPENAI_API_KEY environment variable.")
            return ""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": f"You are a helpful assistant."},
                    {"role": "user", "content": f"{prompt}"}
                ],
                max_tokens=800,
                temperature=0.1,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            return ""
    
    def predict_next_single_activity(self, current_activity: str, query: str, used_activities: List[str] = None) -> Optional[str]:
        """Predict the single most likely next activity from current activity"""
        if used_activities is None:
            used_activities = []
        
        # Get relations for current activity
        relations = self.activity_relation_search_prune(current_activity, query, [])
        
        if not relations:
            print(f"No relations found for activity: {current_activity}")
            return None
        
        all_candidates = []
        
        # Search for candidate activities through each relation
        for relation_data in relations:
            candidate_activities, candidate_names = self.activity_search(relation_data)
            
            if not candidate_activities:
                continue
            
            # Filter out already used activities to avoid cycles
            filtered_candidates = []
            filtered_names = []
            for activity, name in zip(candidate_activities, candidate_names):
                if activity not in used_activities and activity != current_activity:
                    filtered_candidates.append(activity)
                    filtered_names.append(name)
            
            if not filtered_candidates:
                continue
            
            # Score the candidates
            scores = self.score_activity_candidates(
                query, filtered_names, relation_data["score"], relation_data["relation"]
            )
            
            # Add to all candidates
            for i, (activity_id, activity_name) in enumerate(zip(filtered_candidates, filtered_names)):
                all_candidates.append({
                    "activity": activity_id,
                    "name": activity_name,
                    "score": scores[i] if i < len(scores) else 0.0,
                    "relation": relation_data["relation"]
                })
        
        if not all_candidates:
            print(f"No valid candidates found for activity: {current_activity}")
            return None
        
        # Sort by score and return the best candidate
        best_candidate = max(all_candidates, key=lambda x: x["score"])
        print(f"Next activity for '{current_activity}': {best_candidate['name']} (score: {best_candidate['score']:.3f})")
        
        return best_candidate["activity"]
    
    def generate_sequential_activities(self, query: str, initial_activity: str, sequence_length: int = 3) -> Dict:
        """Generate a sequential chain of activities of specified length"""
        sequence = [initial_activity]
        used_activities = [initial_activity]
        
        print(f"=== Generating sequence starting from '{initial_activity}' ===")
        
        for step in range(sequence_length - 1):  # -1 because we already have the initial activity
            current_activity = sequence[-1]
            print(f"\nStep {step + 1}: Finding next activity after '{current_activity}'")
            
            next_activity = self.predict_next_single_activity(current_activity, query, used_activities)
            
            if next_activity is None:
                print(f"Cannot find next activity after '{current_activity}'. Stopping sequence generation.")
                break
            
            sequence.append(next_activity)
            used_activities.append(next_activity)
            print(f"Added '{next_activity}' to sequence")
        
        # Create sequence string
        sequence_str = " -> ".join(sequence)
        
        return {
            "success": len(sequence) > 1,
            "sequence": sequence,
            "sequence_string": sequence_str,
            "length": len(sequence),
            "target_length": sequence_length
        }
    
    def retrieve(self, query: str, initial_activity: str = None, sequence_length: int = 3) -> List[QueryResult]:
        """Main retrieval function for sequential activity prediction"""
        if not initial_activity:
            print("No initial activity provided, using default starting points.")
            # Find initial activity based on query (you might want to implement embedding-based search)
            initial_activity = list(self.graph_client.activity_nodes.keys())[0]  # Placeholder
        
        # Generate sequential activities
        result = self.generate_sequential_activities(query, initial_activity, sequence_length)
        
        # Load graph data to access edge weights
        with open('knowledge_graph.json', 'r') as f:
            graph_data = json.load(f)
        
        # Extract sequence
        sequence = result["sequence"]
        
        # Calculate context by summing weights for each routine
        routine_scores = defaultdict(float)
        edges = graph_data.get('edges', {})
        
        # Iterate through consecutive pairs in the sequence to form edges
        for i in range(len(sequence) - 1):
            from_activity = sequence[i]
            to_activity = sequence[i + 1]
            edge_key = f"{from_activity}\u2192{to_activity}"
            
            if edge_key in edges:
                weight_by_routine = edges[edge_key].get('weight_by_routine', {})
                for routine, weight in weight_by_routine.items():
                    routine_scores[routine] += weight
        
        # Determine the context (routine with highest total score)
        context = max(routine_scores, key=routine_scores.get, default="Unknown") if routine_scores else "Unknown"
        
        # Create formatted output as a list of QueryResult objects
        formatted_result = [
            QueryResult(
                path=sequence,
                score=0.0,  # Score not provided in original result, set to 0.0
                routines=[],  # Ignored as per request
                explanation="",  # Map context to explanation
                context=context
            )
        ]
        return formatted_result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_length", type=int, default=256, help="Max length of LLM output")
    parser.add_argument("--temperature_exploration", type=float, default=0.4, help="Temperature for exploration")
    parser.add_argument("--temperature_reasoning", type=float, default=0, help="Temperature for reasoning")
    parser.add_argument("--width", type=int, default=5, help="Search width (top-k)")
    parser.add_argument("--depth", type=int, default=5, help="Search depth")
    parser.add_argument("--sequence_length", type=int, default=3, help="Length of activity sequence to generate")
    parser.add_argument("--initial_activity", type=str, default="wake up", help="Initial activity to start from")
    
    args = parser.parse_args()
    
    # Load graph data
    with open('knowledge_graph.json', 'r') as f:
        graph_data = json.load(f)
    
    # Initialize components
    graph_client = RoutineGraphClient(graph_data)
    retriever = RoutineToGRetriever(graph_client, args)

    with open('../datasetEvaluateGraph/evaluation_dataset.json', 'r') as f:
        eval_data = json.load(f)

    for query in eval_data:
        predictions = retriever.retrieve(
            query['query_text'], 
            initial_activity=query['start_action'],
            sequence_length=4
        )
        query['predictions'] = predictions
        print("Compare", query['predictions'], query['ground_truth'])

    results = evaluate_ToG_retriever(eval_data, top_k=3, max_depth=3)

    print("\nEvaluation Results:")
    for metric, stats in results.items():
        print(f"{metric}: Mean = {stats['mean']:.4f}, Std = {stats['std']:.4f}")

    

if __name__ == "__main__":
    main()



# Perform sequential retrieval
# result = retriever.retrieve(
#     "I just wake up, what should I do next?", 
#     initial_activity=args.initial_activity,
#     sequence_length=args.sequence_length
# )

# print("Result: ", result)

# print("\n" + "="*50)
# print("=== Sequential Activity Prediction Result ===")
# print("="*50)
# print(f"Query: {result['query']}")
# print(f"Initial Activity: {result['initial_activity']}")
# print(f"Success: {result['success']}")
# print(f"Target Length: {result['target_length']}")
# print(f"Actual Length: {result['actual_length']}")
# print(f"\nGenerated Sequence:")
# print(f"  {result['sequence_string']}")
# print(f"\nReasoning: {result['reasoning']}")

# if result['actual_length'] < result['target_length']:
#     print(f"\nNote: Sequence is shorter than target length due to lack of valid next activities.")


################

# def get_routine_activities(self, routine_name: str) -> List[str]:
#     """Get all activities in a routine"""
#     return self.routine_nodes.get(routine_name, {}).get("activity_nodes", [])

# def find_similar_activities(self, query_embedding: List[float], top_k: int = 10) -> List[Tuple[str, float]]:
#     """Find activities similar to query using embeddings"""
#     similarities = []
#     query_emb = np.array(query_embedding).reshape(1, -1)

#     for activity_name, activity_data in self.activity_nodes.items():
#         if "embeddings" in activity_data:
#             activity_emb = np.array(activity_data["embeddings"]).reshape(1, -1)
#             sim = cosine_similarity(query_emb, activity_emb)[0][0]
#             similarities.append((activity_name, sim))

#     return sorted(similarities, key=lambda x: x[1], reverse=True)[:top_k]
import json
import re
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from collections import defaultdict
import hashlib
import openai
import os
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import math
from gnn_retriever import SequencePredictor
from dotenv import load_dotenv
from eval import evaluate_retriever
load_dotenv()


@dataclass
class QueryResult:
    """Represents a query result with path and scoring"""
    path: List[str]
    score: float
    routines: List[str]
    explanation: str
    context: Optional[str] = None  # Added context field

class GraphRAGRetriever:
    """Retrieves relevant information from the knowledge graph"""
    
    def __init__(self, graph_data: Dict):
        self.graph = graph_data
        self.activity_embeddings = self._load_embeddings()
        self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        
    def _load_embeddings(self) -> Dict[str, np.ndarray]:
        """Load activity embeddings from graph data"""
        embeddings = {}
        for activity, data in self.graph['activity_nodes'].items():
            if data['embeddings']:
                embeddings[activity] = np.array(data['embeddings'])
        return embeddings
    
    def _generate_query_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for query text using all-MiniLM-L6-v2."""
        try:
            embedding = self.embedding_model.encode(text, convert_to_numpy=True)
            return embedding / np.linalg.norm(embedding)  # Normalize
        except Exception as e:
            print(f"Error generating embedding for '{text}': {e}")
            np.random.seed(42)
            return np.random.randn(384) / np.linalg.norm(np.random.randn(384))
    
    def extract_activities_from_query(self, query: str) -> List[str]:
        """Extract activity mentions from natural language query using LLM."""
        try:
            prompt = (
                "Extract activities from the following query and return them in standardized present participle form "
                "(e.g., 'Brush Teeth' -> 'Brushing Teeth'). Return only the list of standardized activity names, "
                "one per line, nothing else.\n"
                "Examples:\n"
                "- Input: 'I want to brush my teeth and make some coffee' -> Output: Brushing Teeth\nMaking Coffee\n"
                "- Input: 'I need to dress up and go for a run' -> Output: Getting Dressed\nExercising\n"
                "\nQuery: {}\nOutput:".format(query)
            )

            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that extracts and standardizes activity names into present participle form."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=100,
                temperature=0.3
            )

            activities = response.choices[0].message.content.strip().split('\n')
            return [activity for activity in activities if activity in self.graph['activity_nodes']]
        except Exception as e:
            print(f"Error extracting activities: {e}")
            return []
    
    def extract_routine_context(self, query: str) -> Optional[str]:
        """Identify routine context using LLM with collapsed graph (routine nodes only)."""
        try:
            routine_descriptions = "\n".join(
                f"- {name}: Contains activities like {', '.join(data['activity_nodes'][:3])}{'...' if len(data['activity_nodes']) > 3 else ''}"
                for name, data in self.graph['routine_nodes'].items()
            )
            prompt = (
                "Given the query and routine descriptions, identify the most likely routine context (e.g., 'Morning Weekday'). "
                "Return only the routine name, nothing else.\n"
                f"Routines:\n{routine_descriptions}\n"
                f"Query: {query}\n"
                "Output:"
            )
            
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that identifies routine contexts from queries."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=50,
                temperature=0.3
            )

            routine = response.choices[0].message.content.strip()
            return routine if routine in self.graph['routine_nodes'] else None
        except Exception as e:
            print(f"Error identifying routine: {e}")
            return None
    
    def find_similar_activities(self, query: str, top_k: int = 1) -> List[Tuple[str, float]]:
        """Find the most similar activity to the query using embeddings."""
        query_embedding = self._generate_query_embedding(query)
        similarities = []
        
        for activity, embedding in self.activity_embeddings.items():
            similarity = np.dot(query_embedding, embedding)
            similarities.append((activity, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    
    def beam_search(self, query, start_activity: str, routine_context: Optional[str], 
                beam_width: int = 1, max_depth: int = 3, min_depth: int = 2,
                use_position_decay: bool = True, use_global_weights: bool = False,
                use_gnn: bool = True) -> List[QueryResult]:

        def get_edge_score(from_activity: str, to_activity: str, depth: int, 
                        has_routine_bonus: float, gnn_probs: Dict[str, float], use_gnn: bool = True) -> tuple[float, bool]:
            """
            Returns: (edge_score, used_routine_weight)
            """
            edge_key = f"{from_activity}→{to_activity}"
            if edge_key not in self.graph['edges']:
                return 0.0, False

            edge = self.graph['edges'][edge_key]
            # print(f"[DEBUG] Traversing edge: {edge_key}, Routine Context: {routine_context}")
            
            # Check if routine-specific weight exists
            has_routine_weight = routine_context in edge['weight_by_routine']
            routine_weight = edge['weight_by_routine'].get(routine_context, 0)
            global_weight = edge['weight_global']
            
            if not use_global_weights and has_routine_weight and routine_weight > 0:
                # Calculate confidence based on sample size
                # Higher weight = more samples = more confidence
                confidence = min(routine_weight / (routine_weight + global_weight), 0.95)
                # Dynamic mixing: prioritize routine weight with confidence
                # alpha controls how much we trust routine vs global
                alpha = 0.75 + (confidence * 0.2)  # Range: 0.75 to 0.95
                
                weight = alpha * routine_weight + (1 - alpha) * global_weight
                
                # Bonus multiplier for using routine-specific path
                # This encourages the search to prefer routine-consistent paths
                routine_bonus = 1.2  # 15% bonus for routine-specific edges
                weight *= routine_bonus
                
                # print(f"[DEBUG] Using ROUTINE weight: routine={routine_weight:.2f}, "
                #     f"global={global_weight:.2f}, alpha={alpha:.3f}, "
                #     f"mixed={weight:.2f} (with {routine_bonus}x bonus)")
            else:
                # Fallback to global weight but with penalty
                weight = global_weight * 0.8  # 15% penalty for non-routine edges
                # print(f"[DEBUG] Routine context '{routine_context}' not available or global weights requested, "
                #     f"using GLOBAL weight {global_weight:.2f} with penalty -> {weight:.2f}")
            
            if use_gnn and from_activity.lower() in gnn_probs:
                # Get GNN probability for this specific edge (if available)
                gnn_prob = gnn_probs.get(to_activity.lower(), 0.01)  # Default low prob for missing
                
                # GNN acts as a multiplier/refinement, not replacement
                # Clip GNN prob to reasonable range [0.1, 1.0] to avoid extreme values
                gnn_factor = max(0.1, min(1.0, gnn_prob / max(gnn_probs.values(), default=1.0)))
                
                # Adaptive GNN influence based on routine confidence
                # Less GNN influence when we have strong routine data
                # gnn_alpha = 0.3 if has_routine_weight else 0.6  # More GNN when routine data is weak
                gnn_alpha = 0.5
                
                #refined_weight = weight * (1 + gnn_alpha * (gnn_factor - 0.5))
                refined_weight = weight * (1 + gnn_alpha * (gnn_factor))

                print(f"[DEBUG] GNN refinement: gnn_prob={gnn_prob:.3f}, factor={gnn_factor:.3f}, "
                    f"alpha={gnn_alpha:.2f}, refined={refined_weight:.3f}")
            else:
                refined_weight = weight
                gnn_factor = 0

            # Apply position decay if enabled, otherwise set to 1.0
            decay = 0.5 ** depth if use_position_decay else 1.0
            
            # Additional path consistency bonus
            # If the entire path has been using routine weights, give extra boost
            consistency_bonus = 1.0 + (has_routine_bonus * 0.1)
            
            edge_score = refined_weight #* decay * consistency_bonus
            
            # print(f"[DEBUG] Edge {edge_key} | Weight={weight:.2f} | Decay={decay:.4f} | "
            #     f"Consistency={consistency_bonus:.3f} | EdgeScore={edge_score:.4f}")
            
            return edge_score, has_routine_weight
        
        def get_gnn_predictions(current_activity: str, context: str) -> Dict[str, float]:
            """Get GNN predictions specifically for current_activity -> next"""
            if not use_gnn:
                return {}
            predictor = SequencePredictor(
                model_path="gnn_model/gnn_model.pt",
                mappings_path="gnn_model/action_index.json",
                routine_weights_path="./knowledge_graph.json"
            )
            if isinstance(context, dict) and 'start_timestamp' in context:
                context["timestamp"] = context["start_timestamp"]
            else:
                context["timestamp"] = "2012-01-06T07:28:30.124935"
            # Use your GNN model to predict next activities from current
            predictions = predictor.predict_next_action(current_activity.lower(), context, top_k=10)
            print(f"[DEBUG] Getting GNN predictions for {predictions}")
            return {action: prob for action, prob in predictions}
        
        # Initialize beam: (path, score, routines, routine_edge_count)
        # routine_edge_count tracks how many edges in path used routine weights
        beams = [([start_activity], 1.0, {routine_context}, 0)]
        final_paths = []

        for depth in range(1, max_depth + 1):
            print(f"\n[DEBUG] === Depth {depth} ===")
            candidates = []
            
            for path, score, routines, routine_edge_count in beams:
                print(f"[DEBUG] Expanding path: {path}")
                current_activity = path[-1]
                # print(f"[DEBUG] Expanding path: {' → '.join(path)} | "
                #     f"CurrentScore={score:.4f} | RoutineEdges={routine_edge_count}/{len(path)-1}")
                gnn_probs = get_gnn_predictions(current_activity, query)
                
                # Get outgoing edges
                outgoing_edges = [
                    (edge_data['to_activity'], edge_key)
                    for edge_key, edge_data in self.graph['edges'].items()
                    if edge_data['from_activity'] == current_activity
                ]

                if not outgoing_edges:
                    # print(f"[DEBUG] No outgoing edges from {current_activity}")
                    # Keep the current path as a candidate even if it can't expand
                    if depth >= min_depth:
                        candidates.append((path, score, routines, routine_edge_count))
                
                for next_activity, edge_key in outgoing_edges:
                    if next_activity not in path:  # Avoid cycles
                        # Calculate routine consistency bonus
                        # Higher if more edges in the path have used routine weights
                        path_length = len(path)
                        routine_ratio = routine_edge_count / max(path_length, 1)
                        has_routine_bonus = routine_ratio  # 0.0 to 1.0
                        
                        edge_score, used_routine = get_edge_score(
                            current_activity, next_activity, depth, has_routine_bonus,
                            gnn_probs, use_gnn=use_gnn
                        )
                        
                        if edge_score > 0:  # Only add valid edges
                            new_score = score * edge_score
                            new_routines = routines.copy()
                            if edge_key in self.graph['edges']:
                                new_routines.update(
                                    self.graph['edges'][edge_key]['weight_by_routine'].keys()
                                )
                            
                            # Track routine edge usage
                            new_routine_count = routine_edge_count + (1 if used_routine else 0)
                            
                            # print(f"[DEBUG] Path Extension: {current_activity} → {next_activity} | "
                            #     f"NewScore={new_score:.4f} | UsedRoutine={used_routine}")

                            candidates.append((
                                path + [next_activity], 
                                new_score, 
                                new_routines,
                                new_routine_count
                            ))

            if not candidates:
                print(f"[DEBUG] No candidates at depth {depth}, stopping early")
                break

            # Sort candidates by score and keep top beam_width
            # Consider keeping more during search (beam_width * 2) for diversity
            candidates.sort(key=lambda x: x[1], reverse=True)
            beams = candidates[:beam_width * 2]  # Keep more candidates during search

            # Collect paths of sufficient length
            if depth >= min_depth:
                for path, score, routines, routine_count in beams:
                    # Calculate path quality metrics
                    routine_coverage = routine_count / (len(path) - 1) if len(path) > 1 else 0
                    
                    explanation = (
                        f"Activity flow ({routine_context}): {' → '.join(path)} | "
                        f"Routine coverage: {routine_coverage:.1%}"
                    )
                    
                    final_paths.append(QueryResult(
                        path=path,
                        score=score,
                        routines=list(routines),
                        explanation=explanation
                    ))

        # Sort and return unique paths
        final_paths.sort(key=lambda x: x.score, reverse=True)
        seen = set()
        unique_results = []
        
        for result in final_paths:
            result.context = routine_context
            path_key = "→".join(result.path)
            if path_key not in seen and len(result.path) >= min_depth + 1:
                seen.add(path_key)
                unique_results.append(result)
                if len(unique_results) >= 5:
                    break
        
        # print(f"\n[DEBUG] === Final Results ===")
        for i, result in enumerate(unique_results, 1):
            print(f"{i}. {' → '.join(result.path)} | Score: {result.score:.6f}")
        
        return unique_results


    
    def query(self, query, query_text: str, top_k: int = 5, max_depth: int = 3) -> List[QueryResult]:
        """
        Main query method - takes natural language and returns ranked results
        """
        print(f"🔍 Processing query: '{query_text}'")
        # Step 1: Identify routine context using LLM
        routine_context = self.extract_routine_context(query_text)
        print(f"   Detected routine: {routine_context}")
        # routine_context = retrieve_similar_document(query_text, top_k=1)[0]['chunk_name']
        # print(f"   Detected routine semantic: {routine_context}")
        query["routine_context"] = routine_context

        # routine_context = query["routine_context"]

        # Step 2: Extract activities
        extracted_activities = self.extract_activities_from_query(query_text)
        print(f"   Extracted activities: {extracted_activities}")
        query["start_action"] = extracted_activities
        # extracted_activities = query["start_action"].title()

        # Step 3: If no direct matches, use similarity search
        start_activity = None
        if extracted_activities:
            start_activity = extracted_activities#[0]  # Take first extracted activity
        else:
            similar_activities = self.find_similar_activities(query_text, top_k=1)
            if similar_activities and similar_activities[0][1] > 0.3:
                start_activity = similar_activities[0][0]
                print(f"   Similar activity: {start_activity}")
        
        if not start_activity:
            return []
        # Step 4: Perform beam search for sequence expansion
        results = self.beam_search(query, start_activity, routine_context, beam_width=15, max_depth=max_depth, min_depth=3) # start_activity
        print("Results:", results)
        # Step 5: Format results
        for result in results:
            result.explanation = f"Recognized activity: {start_activity}\n" + result.explanation
        
        return results[:top_k]
    
    def format_results(self, results: List[QueryResult]) -> str:
        """Format results for display"""
        if not results:
            return "No relevant activities or sequences found."
        
        output = "🎯 Top Routine Sequences:\n\n"
        for i, result in enumerate(results, 1):
            output += f"{i}. **{' → '.join(result.path)}**\n"
            output += f"   Score: {result.score:.3f}\n"
            output += f"   Routines: {', '.join(result.routines) if result.routines else 'General'}\n"
            output += f"   {result.explanation}\n\n"
        
        return output
    
def retrieve_similar_document(query, top_k=5, chunk_filter=None):
    data_dir = 'rag_data'
    index = faiss.read_index(f'{data_dir}/faiss.index')
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    with open(f'{data_dir}/chunks.pkl', 'rb') as f:
        chunks = pickle.load(f)

    query_embedding = model.encode([query], normalize_embeddings=True)
    
    scores, indices = index.search(query_embedding.astype('float32'), len(chunks))
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        chunk = chunks[idx]
        if chunk_filter and chunk['chunk_name'] != chunk_filter:
            continue
        results.append({
            'chunk_name': chunk['chunk_name'],
            'sequence_id': chunk['sequence_id'],
            'content': chunk['content'],
            'score': float(score)
        })
        if len(results) == top_k:
            break
    
    return results


# Example usage and test
if __name__ == "__main__":
    SEMANTIC = False
    GRAPH = True
    # Load the graph built by the context builder
    if GRAPH:
        try:
            with open('knowledge_graph.json', 'r') as f:
                graph_data = json.load(f)
            
            # Initialize retriever
            retriever = GraphRAGRetriever(graph_data)
            
            # Load evaluation dataset
            with open('../datasetEvaluateGraph/evaluation_dataset.json', 'r') as f:
                eval_data = json.load(f)

            results = evaluate_retriever(retriever, eval_data, top_k=5, max_depth=3)

            print("\nEvaluation Results:")
            for metric, stats in results.items():
                print(f"{metric}: Mean = {stats['mean']:.4f}, Std = {stats['std']:.4f}")

            # # Test queries
            test_queries = [
                # "I'm making coffee in the morning",
                "What should I do after I do personal hygiene on weekends?",
                # "I just brushed my teeth, what's next?",
                # "Weekend morning routine", 
            ]
            
            for query_text in test_queries:
                print(f"\n📝 Query: '{query_text}'")
                print("-" * 40)
                query_dict = {"query_text": query_text, "start_timestamp": "2012-01-06T07:28:30.124935"}
                results = retriever.query(query_dict, query_text, top_k=3)
                formatted = retriever.format_results(results)
                print(formatted)
                
        except FileNotFoundError:
            print("❌ Please run the Context Builder first to generate 'knowledge_graph.json'")
    elif SEMANTIC:
        # Initialize the embedding model
        # embedding_model = SentenceTransformer('multi-qa-mpnet-base-dot-v1')
        
        # Example query for hh110 night routine insights
        query = "I'm wake up in Monday morning, what should I do next?"

        # Retrieve similar documents
        results = retrieve_similar_document(query, top_k=3)#[0]['content']
        print("Results:", results)

        # Print results
        # print(f"\n📝 Query: '{query}'")
        # for r in results:
        #     print(f"{r['chunk_name']}: {r['score']:.4f}")
        #     print(r['content'][:100])
        #     print()

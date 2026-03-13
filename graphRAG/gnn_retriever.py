"""
Sequence Retrieval Script for Behavioral Prediction
Uses trained GNN to predict future action sequences with beam search
"""

import json
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np
from collections import defaultdict
import heapq
import re
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import openai
import os
from eval import *
from torch_geometric.nn import GatedGraphConv
from gnn_builder import GGNNSequencePredictor, ActionGraphBuilder
from dotenv import load_dotenv
load_dotenv()

@dataclass
class QueryResult:
    path: List[str]
    score: float
    routines: List[str]
    explanation: str
    context: Optional[str] = None


class SequencePredictor:
    """Predicts future action sequences using trained GNN"""
    
    def __init__(self, model_path='models/gnn_model.pt', 
                 mappings_path='models/action_index.json',
                 routine_weights_path=None):
        
        # Load model
        checkpoint = torch.load(model_path, map_location='cpu')
        self.model = GGNNSequencePredictor(
            checkpoint['input_dim'],
            checkpoint['hidden_dim'],
            checkpoint['output_dim'],
            checkpoint['num_layers']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Load mappings
        with open(mappings_path, 'r') as f:
            mappings = json.load(f)
        
        self.action_to_id = mappings['action_to_id']
        self.id_to_action = {int(k): v for k, v in mappings['id_to_action'].items()}
        self.location_to_id = mappings['location_to_id']
        self.sensor_to_id = mappings['sensor_to_id']
        self.routine_to_id = mappings['routine_to_id']
        
        # Load routine weights if provided
        self.routine_weights = {}
        if routine_weights_path:
            try:
                with open(routine_weights_path, 'r') as f:
                    self.routine_weights = json.load(f)
            except:
                print(f"Warning: Could not load routine weights from {routine_weights_path}")
        
        print(f"Model loaded: {len(self.action_to_id)} actions")
    
    def extract_action_from_query(self, query, routine_context=None):
        """
        Extract action from natural language query
        Simple rule-based extraction (can be enhanced with LLM)
        """
        query_lower = query["query_text"].lower()
        
        # Common patterns
        patterns = [
            r"just (?:did|finished|completed) (.+)",
            r"(?:doing|performing) (.+)",
            r"currently (.+)",
            r"after (.+)",
        ]
        
        extracted_action = None
        
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                extracted_action = match.group(1).strip()
                break
        
        if not extracted_action:
            # Try to find any known action in the query
            for action in self.action_to_id.keys():
                if action.lower() in query_lower:
                    extracted_action = action
                    break
        
        # Extract routine context
        if routine_context is None:
            routine_keywords = ['morning', 'evening', 'afternoon', 'night', 'weekday', 'weekend']
            for keyword in routine_keywords:
                if keyword in query_lower:
                    routine_context = keyword
                    break
        
        # Other context (location, sensors, timestamp)
        other_context = {}
        if 'location' in query:
            other_context['location'] = query['location']
        # if 'sensors' in query:
        #     other_context['sensors'] = query['sensors']
        if 'start_timestamp' in query:
            other_context['timestamp'] = query['start_timestamp']
        if 'routine_context' in query:
            other_context['routine_context'] = query["routine_context"]
        
        return extracted_action, routine_context, other_context
    
    def encode_time_features(self, timestamp_str):
        """Encode timestamp as sin/cos features (MUST match training)"""
        try:
            dt = datetime.fromisoformat(timestamp_str)
            hour = dt.hour + dt.minute / 60.0
            
            # Cyclical encoding for hour
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)
            
            # Day of week encoding
            day_of_week = dt.weekday()  # 0=Monday, 6=Sunday
            day_sin = np.sin(2 * np.pi * day_of_week / 7)
            day_cos = np.cos(2 * np.pi * day_of_week / 7)
            
            return [hour_sin, hour_cos, day_sin, day_cos]
        except:
            return [0.0, 0.0, 0.0, 0.0]
    
    def create_node_features(self, action, other_context, prev_timestamp=None):
        """
        Create a feature vector for prediction that MATCHES training format
        """
        # Action one-hot
        action_vec = [0.0] * len(self.action_to_id)
        if action in self.action_to_id:
            action_vec[self.action_to_id[action]] = 1.0
        else:
            print(f"Warning: Unknown action '{action}', using zero vector")
        
        # Time features (hour + day of week) - MUST match training
        timestamp = other_context["timestamp"]
        time_features = self.encode_time_features(timestamp)
        
        # Location one-hot
        location_vec = [0.0] * len(self.location_to_id)
        if 'location' in other_context:
            location = other_context['location']
            if location in self.location_to_id:
                location_vec[self.location_to_id[location]] = 1.0
        
        # Routine context one-hot
        routine_context = other_context.get('routine_context', 'Unknown')
        if routine_context not in self.routine_to_id:
            print(f"Warning: Unknown routine '{routine_context}', using zero vector")
            routine_vec = [0.0] * len(self.routine_to_id)
        else:
            routine_vec = [0.0] * len(self.routine_to_id)
            routine_vec[self.routine_to_id[routine_context]] = 1.0
        
        # Concatenate: action + time(4) + location + time_delta(1)
        features = action_vec + time_features + location_vec + routine_vec
        
        return features
    
    def predict_next_action(self, current_action, other_context, top_k=5):
        """
        Predict top-k next actions given current action
        Returns list of (action_name, probability) tuples
        """
        if current_action not in self.action_to_id:
            print(f"Warning: Unknown action '{current_action}'")
            return []
        
        # Create feature vector for current action
        features = self.create_node_features(current_action, other_context)
        x = torch.tensor([features], dtype=torch.float)
        
        # Create dummy edge (self-loop for single node prediction)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        
        # Get predictions
        with torch.no_grad():
            logits = self.model(x, edge_index)
            probs = F.softmax(logits[0], dim=0)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probs, min(top_k, len(probs)))
        
        results = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            action_name = self.id_to_action[idx]
            results.append((action_name, prob))
        
        return results
    
    def get_routine_weight(self, action_from, action_to, routine_context):
        """Get routine-based transition weight with confidence calculation"""
        if not self.routine_weights or not routine_context:
            return 0.5
        
        edge_key = f"{action_from}\u2192{action_to}"
        if edge_key not in self.routine_weights['edges']:
            return 0.5
        edge = self.routine_weights['edges'][edge_key]
        has_routine_weight = routine_context in edge['weight_by_routine']
        routine_weight = edge['weight_by_routine'].get(routine_context, 0)
        global_weight = edge['weight_global']
        
        if has_routine_weight and routine_weight > 0:
            # Calculate confidence based on sample size (V1 feature)
            confidence = min(routine_weight / (routine_weight + global_weight + 1e-6), 0.95)
            # Dynamic mixing: prioritize routine weight with confidence
            alpha_conf = 0.75 + (confidence * 0.2)  # Range: 0.75 to 0.95
            weight = alpha_conf * routine_weight + (1 - alpha_conf) * global_weight
            # Bonus for routine-specific path (V1 feature)
            routine_bonus = 1.15  # 15% bonus
            return weight * routine_bonus
        else:
            # Penalty for non-routine edges (V1 feature)
            return global_weight * 0.85
    
    def get_edge_score(self, from_action, to_action, routine_context, gnn_prob, 
                  path_routine_ratio: float, use_hybrid: bool = True, alpha: float = 0.7):
        """Enhanced edge scoring with V1's bonuses and confidence (excluding decay)"""
        used_routine = False
        
        if use_hybrid and routine_context:
            # Get routine weight and determine if routine-specific was used
            routine_weight = self.get_routine_weight(from_action, to_action, routine_context)
            base_weight = routine_weight
            used_routine = routine_context in self.routine_weights['edges'].get(f"{from_action}\u2192{to_action}", {}).get('weight_by_routine', {})
        else:
            base_weight = 0  # Neutral weight when not using hybrid
        
        # Hybrid GNN + routine weight
        hybrid_score = alpha * gnn_prob + (1 - alpha) * base_weight
        
        # Path consistency bonus (V1 feature)
        # Higher bonus if path has been consistently using routine weights
        consistency_bonus = 1.0 + (path_routine_ratio * 0.1)  # Up to 10% bonus
        
        final_score = hybrid_score * consistency_bonus
        return final_score, used_routine

    def beam_search_predict(self, start_action, other_context, depth=3, beam_width=5, 
                        top_k=3, use_hybrid=True, routine_context=None,
                        alpha=0.7, min_length=None):

        if start_action not in self.action_to_id:
            print(f"Error: Unknown starting action '{start_action}'")
            return []
        
        min_length = min_length or depth
        
        # Fixed high GNN top_k for diversity (independent of beam_width)
        gnn_top_k = max(10, top_k * 3)  # Enough candidates for branching
        
        # Initialize beam: (sequence, log_score, routines_set, routine_edge_count)
        initial_routines = {routine_context} if routine_context else set()
        beam = [([start_action], 0.0, initial_routines, 0)]
        
        for step in range(1, depth + 1):
            print(f"\n[DEBUG] === Step {step} ===")
            candidates = []
            
            for sequence, score, routines, routine_edge_count in beam:
                current_action = sequence[-1]
                
                # Always use fixed high top_k for GNN predictions
                next_actions = self.predict_next_action(current_action, other_context, 
                                                        top_k=gnn_top_k)
                print(f"Expanding from {current_action}, GNN predictions: {[(a,p) for a,p in next_actions[:5]]}...")  # Truncated print
                
                for next_action, gnn_prob in next_actions:
                    if next_action in sequence:  # Full cycle avoidance
                        continue
                    
                    path_length = len(sequence)
                    routine_ratio = routine_edge_count / max(path_length - 1, 1)
                    
                    edge_score, used_routine = self.get_edge_score(
                        current_action, next_action, routine_context, gnn_prob,
                        routine_ratio, use_hybrid, alpha
                    )
                    
                    if edge_score > 0:
                        log_edge_score = np.log(edge_score + 1e-10)
                        new_score = score + log_edge_score
                        
                        new_routines = routines.copy()
                        edge_key = f"{current_action}→{next_action}"
                        if edge_key in self.routine_weights.get('edges', {}):
                            new_routines.update(self.routine_weights['edges'][edge_key]['weight_by_routine'].keys())
                        
                        new_routine_count = routine_edge_count + (1 if used_routine else 0)
                        new_sequence = sequence + [next_action]
                        candidates.append((new_sequence, new_score, new_routines, new_routine_count))
            
            if not candidates:
                print(f"[DEBUG] No candidates at step {step}, stopping early")
                break
            
            candidates.sort(key=lambda x: x[1], reverse=True)
            
            if beam_width == 1:
                # Greedy mode
                if step < depth:
                    # Keep only the SINGLE best for continuing
                    beam = [candidates[0]]
                    print(f"[DEBUG] Greedy: Kept 1/ {len(candidates)} candidates")
                else:
                    # At LAST step: Branch to top_k for diversity
                    beam = candidates[:top_k]
                    print(f"[DEBUG] Greedy final: Branched to top {top_k}/{len(candidates)} endings")
            else:
                # Normal beam search
                intermediate = candidates[:beam_width * 2]
                beam = heapq.nlargest(beam_width, intermediate, key=lambda x: x[1])
                print(f"[DEBUG] Beam: {len(candidates)} candidates -> {len(beam)} in beam")
        
        # Rest remains the same: Collect from final beam (now has up to top_k for greedy)
        valid_results = []
        for sequence, score, routines, routine_count in beam:
            if len(sequence) >= min_length:
                routine_coverage = routine_count / max(len(sequence) - 1, 1)
                explanation = (
                    f"Activity flow ({routine_context}): {' → '.join(sequence)} | "
                    f"Routine coverage: {routine_coverage:.1%} | "
                    f"Routine edges: {routine_count}/{len(sequence)-1}"
                )
                valid_results.append({
                    'path': sequence,
                    'log_score': score,
                    'routines': list(routines),
                    'routine_coverage': routine_coverage,
                    'explanation': explanation,
                    'context': routine_context
                })
        
        # Deduplication and top_k (now beam has enough for top_k in greedy)
        seen = set()
        unique_results = []
        valid_results.sort(key=lambda x: x['log_score'], reverse=True)
        
        for result in valid_results:
            path_key = "→".join(result['path'])
            if path_key not in seen:
                seen.add(path_key)
                if valid_results:
                    max_log_score = max(r['log_score'] for r in valid_results)
                    normalized_score = np.exp(result['log_score'] - max_log_score)
                    result['normalized_score'] = normalized_score
                unique_results.append(result)
                if len(unique_results) >= top_k:
                    break
        
        print(f"\n[DEBUG] === Final Results ({len(unique_results)} unique) ===")
        for i, result in enumerate(unique_results, 1):
            path_str = ' → '.join(result['path'])
            print(f"{i}. {path_str} | Score: {result.get('normalized_score', 0):.6f} | "
                f"Routine Coverage: {result['routine_coverage']:.1%}")
        
        return unique_results
    
    def predict_sequences(self, query, depth=3, top_k=3, use_hybrid=True, 
                         routine_context=None, beam_width=5, alpha=0.7):
        # Extract action and routine
        start_action, extracted_routine, other_context = self.extract_action_from_query(
            query, routine_context
        )
        
        # Run beam search (Use the action and routine from query if available)
        sequences = self.beam_search_predict(
            start_action=query["start_action"],
            other_context=other_context,
            depth=depth,
            beam_width=beam_width,
            top_k=top_k,
            use_hybrid=use_hybrid,
            routine_context=query["routine_context"],
            alpha=alpha
        )
        
        return sequences, routine_context


def main():
    parser = argparse.ArgumentParser(description='Predict action sequences')
    parser.add_argument('--depth', type=int, default=3, 
                       help='Length of predicted sequence')
    parser.add_argument('--top_k', type=int, default=5, 
                       help='Number of sequences to return')
    parser.add_argument('--beam_width', type=int, default=5, 
                       help='Beam search width')
    parser.add_argument('--use_hybrid', action='store_true', 
                       help='Use hybrid GNN + routine scoring')
    parser.add_argument('--routine', type=str, default=None, 
                       help='Routine context (e.g., morning, evening)')
    parser.add_argument('--alpha', type=float, default=0.7, 
                       help='Weight for GNN score in hybrid mode')
    parser.add_argument('--model_path', type=str, default='gnn_model/gnn_model.pt',
                       help='Path to trained model')
    parser.add_argument('--mappings_path', type=str, default='gnn_model/action_index.json',
                       help='Path to action mappings')
    parser.add_argument('--routine_weights', type=str, default=None,
                       help='Path to routine weights JSON')
    
    args = parser.parse_args()
    
    # query ={
    #     'query_text': "Just dress in night weekend",
    #     'timestamp': "2011-11-04T21:43:01.022982",
    #     'location': "Bedroom",
    #     'sensors': ["closet", "dresser"]
    # }



    # Initialize predictor
    print("Loading model...")
    predictor = SequencePredictor(
        model_path=args.model_path,
        mappings_path=args.mappings_path,
        routine_weights_path="./knowledge_graph.json"
    )
    
    with open('../datasetEvaluateGraph/evaluation_dataset_freq.json', 'r') as f:
        eval_data = json.load(f)

    for query in eval_data:
        print(f"\nQuery: '{query['query_text']}'")
        sequences, routine_context = predictor.predict_sequences(
            query=query,
            depth=args.depth,
            top_k=5,
            use_hybrid=False,
            routine_context=args.routine,
            beam_width=2,
            alpha= 0.5
        )
        predictions = []
        if not sequences:
            print("No sequences could be generated.")
        else:
            for seq in sequences:
                predictions.append(QueryResult(
                    path=seq['path'],
                    score=seq['normalized_score'],
                    routines=[routine_context] if routine_context else [],
                    explanation="Predicted by GNN",
                    context=routine_context
                ))
        query["predictions"] = predictions
    results = evaluate_ToG_retriever(eval_data, top_k=5, max_depth=3)
    print("\nEvaluation Results:")
    for metric, stats in results.items():
        print(f"{metric}: Mean = {stats['mean']:.4f}, Std = {stats['std']:.4f}")

    # # Predict sequences
    # print(f"\nQuery: '{query['query_text']}'")
    # print(f"Parameters: depth={args.depth}, top_k={args.top_k}, "
    #       f"hybrid={args.use_hybrid}, alpha={args.alpha}\n")
    


    
    # # Display results
    # print("\n" + "="*60)
    # print("PREDICTED ACTION SEQUENCES")
    # print("="*60)
    
    # if not sequences:
    #     print("No sequences could be generated.")
    # else:
    #     for i, (seq, score) in enumerate(sequences, 1):
    #         print(f"\n{i}. Score: {score:.4f}")
    #         print("   Sequence:")
    #         for j, action in enumerate(seq, 1):
    #             print(f"      {j}. {action}")
    
    # print("\n" + "="*60)
    
    # # Return as JSON for programmatic use
    # output = {
    #     'query': query['content'],
    #     'sequences': [
    #         {
    #             'actions': seq,
    #             'score': float(score)
    #         }
    #         for seq, score in sequences
    #     ]
    # }
    
    # Save to file
    # with open('predicted_sequences.json', 'w') as f:
    #     json.dump(output, f, indent=2)
    
    # print("\nResults saved to 'predicted_sequences.json'")


if __name__ == '__main__':
    main()
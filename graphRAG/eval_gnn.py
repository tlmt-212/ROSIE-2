import argparse
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from gnn_builder import GGNNSequencePredictor, ActionGraphBuilder


class UnseenNodePredictor:
    """Predict next actions for completely unseen query nodes"""
    
    def __init__(self, model_dir='gnn_model'):
        self.model_dir = Path(model_dir)
        
        # Load mappings
        with open(self.model_dir / 'action_index.json', 'r') as f:
            mappings = json.load(f)
            self.action_to_id = mappings['action_to_id']
            self.id_to_action = {int(k): v for k, v in mappings['id_to_action'].items()}
            self.location_to_id = mappings['location_to_id']
            self.routine_to_id = mappings['routine_to_id']
        
        # Load model
        checkpoint = torch.load(self.model_dir / 'gnn_model.pt')
        self.model = GGNNSequencePredictor(
            checkpoint['input_dim'],
            checkpoint['hidden_dim'],
            checkpoint['output_dim'],
            checkpoint['num_layers']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded (val_acc: {checkpoint['best_val_acc']:.4f})")
        print(f"Vocab: {len(self.action_to_id)} actions, "
              f"{len(self.location_to_id)} locations, "
              f"{len(self.routine_to_id)} routines")
    
    def encode_time_features(self, timestamp_str):
        """Encode timestamp as sin/cos features"""
        try:
            dt = datetime.fromisoformat(timestamp_str)
            hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
            
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)
            
            day_of_week = dt.weekday()
            day_sin = np.sin(2 * np.pi * day_of_week / 7)
            day_cos = np.cos(2 * np.pi * day_of_week / 7)
            
            return [hour_sin, hour_cos, day_sin, day_cos]
        except:
            return [0.0, 0.0, 0.0, 0.0]
    
    def create_query_features(self, query):
        """Create feature vector for unseen query node"""
        # Action one-hot
        action = query['start_action']
        if action not in self.action_to_id:
            print(f"Warning: Unknown action '{action}', using zero vector")
            action_vec = [0.0] * len(self.action_to_id)
        else:
            action_vec = [0.0] * len(self.action_to_id)
            action_vec[self.action_to_id[action]] = 1.0
        
        # Time features
        time_features = self.encode_time_features(query.get('start_timestamp', '2012-01-01T00:00:00'))
        
        # Location one-hot
        location = query.get('location', 'Unknown')
        if location not in self.location_to_id:
            print(f"Warning: Unknown location '{location}', using zero vector")
            location_vec = [0.0] * len(self.location_to_id)
        else:
            location_vec = [0.0] * len(self.location_to_id)
            location_vec[self.location_to_id[location]] = 1.0
        
        # Routine context one-hot
        routine_context = query.get('routine_context', 'Unknown')
        if routine_context not in self.routine_to_id:
            print(f"Warning: Unknown routine '{routine_context}', using zero vector")
            routine_vec = [0.0] * len(self.routine_to_id)
        else:
            routine_vec = [0.0] * len(self.routine_to_id)
            routine_vec[self.routine_to_id[routine_context]] = 1.0
        
        # Concatenate: action + time + location + routine
        features = action_vec + time_features + location_vec + routine_vec
        
        return features
    
    def predict_standalone(self, query, top_k=5):
        """
        Predict next action for a standalone unseen node (no graph context).
        This is the most challenging scenario - pure cold start.
        """
        # Create feature vector
        features = self.create_query_features(query)
        x = torch.tensor([features], dtype=torch.float)
        
        # Create minimal graph (single isolated node)
        edge_index = torch.tensor([[], []], dtype=torch.long)
        
        # Predict
        with torch.no_grad():
            logits = self.model(x, edge_index)
            probs = F.softmax(logits[0], dim=0)
            
            # Get top-k predictions
            top_probs, top_indices = probs.topk(top_k)
            
            predictions = []
            for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
                predictions.append({
                    'action': self.id_to_action[idx],
                    'probability': prob
                })
        
        return predictions
    
    def evaluate_queries(self, query_file, output_file=None):
        """Evaluate on a set of query nodes and compare to ground truth"""
        # Load queries
        with open(query_file, 'r') as f:
            queries = json.load(f)
        
        if not isinstance(queries, list):
            queries = [queries]
        
        results = []
        metrics = {
            'total': 0,
            'top1_correct': 0,
            'top3_correct': 0,
            'top5_correct': 0,
            'mrr': 0.0  # Mean Reciprocal Rank
        }
        
        print(f"\n=== Evaluating {len(queries)} Query Nodes ===\n")
        
        for query in queries:
            query_id = query.get('query_id', 'unknown')
            ground_truth = query.get('ground_truth', [])
            
            # Predict
            predictions = self.predict_standalone(query, top_k=10)
            predicted_actions = [p['action'] for p in predictions]
            
            # Compute metrics
            metrics['total'] += 1
            
            # Check if any ground truth in top-k
            top1_match = predicted_actions[0] in ground_truth if len(predicted_actions) > 0 else False
            top3_match = any(a in ground_truth for a in predicted_actions[:3])
            top5_match = any(a in ground_truth for a in predicted_actions[:5])
            
            if top1_match:
                metrics['top1_correct'] += 1
            if top3_match:
                metrics['top3_correct'] += 1
            if top5_match:
                metrics['top5_correct'] += 1
            
            # Mean Reciprocal Rank
            for rank, action in enumerate(predicted_actions, 1):
                if action in ground_truth:
                    metrics['mrr'] += 1.0 / rank
                    break
            
            # Store result
            result = {
                'query_id': query_id,
                'query_text': query.get('query_text', ''),
                'start_action': query['start_action'],
                'routine_context': query.get('routine_context', 'Unknown'),
                'location': query.get('location', 'Unknown'),
                'ground_truth': ground_truth,
                'predictions': predictions[:5],
                'top1_correct': top1_match,
                'top3_correct': top3_match,
                'top5_correct': top5_match
            }
            results.append(result)
            
            # Print result
            print(f"Query: {query_id}")
            print(f"  Context: {query['start_action']} at {query.get('location', 'N/A')} ({query.get('routine_context', 'N/A')})")
            print(f"  Ground Truth: {', '.join(ground_truth)}")
            print(f"  Predictions:")
            for i, pred in enumerate(predictions[:5], 1):
                marker = "✓" if pred['action'] in ground_truth else "✗"
                print(f"    {i}. {pred['action']:20s} ({pred['probability']:.3f}) {marker}")
            print()
        
        # Compute final metrics
        if metrics['total'] > 0:
            metrics['top1_accuracy'] = metrics['top1_correct'] / metrics['total']
            metrics['top3_accuracy'] = metrics['top3_correct'] / metrics['total']
            metrics['top5_accuracy'] = metrics['top5_correct'] / metrics['total']
            metrics['mrr'] = metrics['mrr'] / metrics['total']
        
        # Print summary
        print("\n=== Evaluation Summary ===")
        print(f"Total queries: {metrics['total']}")
        print(f"Top-1 Accuracy: {metrics['top1_accuracy']:.4f} ({metrics['top1_correct']}/{metrics['total']})")
        print(f"Top-3 Accuracy: {metrics['top3_accuracy']:.4f} ({metrics['top3_correct']}/{metrics['total']})")
        print(f"Top-5 Accuracy: {metrics['top5_accuracy']:.4f} ({metrics['top5_correct']}/{metrics['total']})")
        print(f"Mean Reciprocal Rank: {metrics['mrr']:.4f}")
        
        # Analyze by routine context
        routine_performance = defaultdict(lambda: {'total': 0, 'correct': 0})
        for result in results:
            routine = result['routine_context']
            routine_performance[routine]['total'] += 1
            if result['top3_correct']:
                routine_performance[routine]['correct'] += 1
        
        print("\n=== Performance by Routine Context (Top-3) ===")
        for routine in sorted(routine_performance.keys()):
            perf = routine_performance[routine]
            acc = perf['correct'] / perf['total'] if perf['total'] > 0 else 0
            print(f"  {routine:20s}: {acc:.3f} ({perf['correct']}/{perf['total']})")
        
        # Save results
        if output_file:
            output_data = {
                'metrics': metrics,
                'results': results,
                'routine_performance': {k: dict(v) for k, v in routine_performance.items()}
            }
            with open(output_file, 'w') as f:
                json.dump(output_data, f, indent=2)
            print(f"\nResults saved to {output_file}")
        
        return results, metrics


def main():

    # Initialize predictor
    predictor = UnseenNodePredictor("./gnn_model")
    
    # Evaluate queries
    predictor.evaluate_queries("../datasetEvaluateGraph/evaluation_dataset.json", "test_output.json")


if __name__ == '__main__':
    main()
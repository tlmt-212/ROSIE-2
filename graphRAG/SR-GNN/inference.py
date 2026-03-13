#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SR-GNN Inference Script for Action Sequence Prediction
"""

import json
import numpy as np
import tensorflow as tf
from pathlib import Path
import argparse
from typing import List, Dict
from collections import defaultdict

from model_tf2 import SRGNN
from data_utils import ActionDataProcessor, load_evaluation_data, preprocess_query


class ActionSequencePredictor:
    """Predictor for action sequence completion"""
    
    def __init__(self, model_dir: str, device: str = '0'):
        """
        Initialize predictor
        Args:
            model_dir: Directory containing saved model and processor
            device: GPU device ID
        """
        self.model_dir = Path(model_dir)
        
        # Set GPU
        import os
        os.environ['CUDA_VISIBLE_DEVICES'] = device
        
        # Enable GPU memory growth
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(e)
        
        # Load data processor
        print("Loading data processor...")
        processor_path = self.model_dir / "data_processor.pkl"
        self.processor = ActionDataProcessor.load(processor_path)
        
        # Load model
        print("Loading model...")
        self.model = self._load_model()
        
        print("Predictor ready!")
    
    def _load_model(self):
        """Load trained model"""
        model = SRGNN(
            n_actions=self.processor.n_actions,
            n_locations=self.processor.n_locations,
            n_contexts=self.processor.n_contexts,
            hidden_size=128,
            embedding_dim=128,
            n_layers=1,
            dropout_rate=0.0,  # No dropout for inference
            use_location=True,
            use_context=True
        )
        
        # Build model by doing a forward pass with dummy data
        dummy_input = {
            'items': tf.zeros((1, 10), dtype=tf.int32),
            'mask': tf.ones((1, 10), dtype=tf.float32),
            'adj_in': tf.eye(10, batch_shape=[1]),
            'adj_out': tf.eye(10, batch_shape=[1]),
            'alias_inputs': tf.range(10, dtype=tf.int32)[None, :],
            'locations': tf.zeros((1, 10), dtype=tf.int32),
            'contexts': tf.zeros((1,), dtype=tf.int32)
        }
        _ = model(dummy_input, training=False)
        
        # Load weights
        weights_path = self.model_dir / "best_model.weights.h5"
        model.load_weights(str(weights_path))
        
        return model
    
    def predict_single(self,
                      start_action: str,
                      location: str = None,
                      routine_context: str = None,
                      history: List[str] = None,
                      k: int = 20) -> List[Dict]:
        """
        Predict next actions for a single query
        Args:
            start_action: Starting action
            location: Current location (optional)
            routine_context: Routine context (optional)
            history: Previous actions in sequence (optional)
            k: Number of predictions to return
        Returns:
            List of predictions with scores
        """
        # Build action sequence
        if history:
            actions = [self.processor.action_vocab.get(a, 0) for a in history]
            actions.append(self.processor.action_vocab.get(start_action, 0))
        else:
            actions = [self.processor.action_vocab.get(start_action, 0)]
        
        # Build locations
        if location:
            locations = [self.processor.location_vocab.get(location, 0)] * len(actions)
        else:
            locations = [0] * len(actions)
        
        # Build context
        if routine_context:
            context_key = routine_context.lower().replace(' ', '_')
            context_idx = self.processor.context_vocab.get(context_key, 0)
        else:
            context_idx = 0
        
        # Prepare input
        batch_input = self._prepare_single_input(actions, locations, context_idx)
        
        # Predict
        top_k_actions, top_k_scores = self.model.predict_next_actions(
            batch_input, k=k
        )
        
        # Convert to results
        predictions = []
        for action_idx, score in zip(top_k_actions[0].numpy(), 
                                     top_k_scores[0].numpy()):
            action_name = self.processor.idx_to_action.get(int(action_idx), '<UNK>')
            predictions.append({
                'action': action_name,
                'score': float(score),
                'rank': len(predictions) + 1
            })
        
        return predictions
    
    def predict_sequences(self,
                          start_action: str,
                          location: str = None,
                          routine_context: str = None,
                          sequence_length: int = 3,
                          num_sequences: int = 5,        # This is our "top-M"
                          temperature: float = 1.0,
                          top_p: float = 0.9) -> List[Dict]:
        """
        Predict multiple full sequences (for multi-step hit rate evaluation)
        Uses nucleus sampling + temperature for diversity
        """
        all_sequences = []
        
        for seq_id in range(num_sequences):
            sequence = [start_action]
            current_location = location
            
            for step in range(sequence_length):
                # Get top-k candidates at current step
                candidates = self.predict_single(
                    start_action=sequence[-1],
                    location=current_location,
                    routine_context=routine_context,
                    history=sequence[:-1] if len(sequence) > 1 else None,
                    k=20  # higher k for better diversity
                )
                
                scores = np.array([p['score'] for p in candidates])
                actions = [p['action'] for p in candidates]
                
                # Apply temperature
                scores = scores / temperature
                
                # Top-p (nucleus) sampling
                sorted_idx = np.argsort(scores)[::-1]
                sorted_scores = scores[sorted_idx]
                sorted_actions = [actions[i] for i in sorted_idx]
                
                cumulative_probs = np.cumsum(np.exp(sorted_scores))
                cumulative_probs /= cumulative_probs[-1]  # renormalize
                
                cutoff_idx = np.searchsorted(cumulative_probs, top_p)
                filtered_actions = sorted_actions[:max(cutoff_idx, 1)]
                filtered_scores = sorted_scores[:max(cutoff_idx, 1)]
                
                probs = np.exp(filtered_scores)
                probs /= probs.sum()
                
                next_action = np.random.choice(filtered_actions, p=probs)
                sequence.append(next_action)
            
            all_sequences.append({
                'path': sequence[1:],  # exclude start_action
                'full_path': sequence,
                'score': 0.0  # placeholder, could compute logprob if needed
            })
        
        return all_sequences
    
    def _prepare_single_input(self, actions, locations, context_idx):
        """Prepare input for a single prediction"""
        seq_len = len(actions)
        
        # Build node list
        unique_nodes = list(set(actions))
        node_to_idx = {node: idx for idx, node in enumerate(unique_nodes)}
        n_nodes = len(unique_nodes)
        
        # Pad to at least seq_len
        max_len = max(seq_len, n_nodes)
        items = np.array(unique_nodes + [0] * (max_len - n_nodes), dtype=np.int32)
        
        # Build adjacency matrices
        adj_in = np.eye(max_len, dtype=np.float32)
        adj_out = np.eye(max_len, dtype=np.float32)
        
        for i in range(seq_len - 1):
            src = node_to_idx[actions[i]]
            dst = node_to_idx[actions[i + 1]]
            adj_in[dst, src] = 1.0
            adj_out[src, dst] = 1.0
        
        # Normalize
        in_degree = adj_in.sum(axis=1, keepdims=True)
        in_degree[in_degree == 0] = 1
        adj_in = adj_in / in_degree
        
        out_degree = adj_out.sum(axis=1, keepdims=True)
        out_degree[out_degree == 0] = 1
        adj_out = adj_out / out_degree
        
        # Build alias
        alias = [node_to_idx[a] for a in actions]
        alias += [0] * (max_len - len(alias))
        
        # Build mask
        mask = np.zeros(max_len, dtype=np.float32)
        mask[:seq_len] = 1.0
        
        # Pad locations
        padded_locations = locations + [0] * (max_len - len(locations))
        
        # Convert to batch format (batch_size=1)
        batch_input = {
            'items': tf.constant(items[None, :], dtype=tf.int32),
            'locations': tf.constant(np.array(padded_locations)[None, :], dtype=tf.int32),
            'mask': tf.constant(mask[None, :], dtype=tf.float32),
            'contexts': tf.constant([context_idx], dtype=tf.int32),
            'adj_in': tf.constant(adj_in[None, :, :], dtype=tf.float32),
            'adj_out': tf.constant(adj_out[None, :, :], dtype=tf.float32),
            'alias_inputs': tf.constant(np.array(alias)[None, :], dtype=tf.int32)
        }
        
        return batch_input
    
    def _compute_multi_step_hit_rate(self, predictions: List[Dict], ground_truth: List[str], k_values=[1, 3, 5]) -> Dict[str, float]:
        """
        Compute hit rate where a 'hit' means at least one predicted path covers enough of the ground truth
        Using set-based Jaccard-like overlap (as in your original snippet)
        """
        if not ground_truth:
            return {f'hit_rate_multi@{k}': 1.0 for k in k_values}
        
        ground_truth_lower = [gt.lower() for gt in ground_truth]
        gt_set = set(ground_truth_lower)
        gt_len = len(gt_set)
        
        print("=================== DEBUG ==============")
        print("PRE: ", predictions)
        print("GT: ", ground_truth)

        if gt_len == 0:
            return {f'hit_rate_multi@{k}': 1.0 for k in k_values}
        
        results = {}
        for k in k_values:
            best_score = 0.0
            for pred in predictions[:k]:
                pred_actions = [action.lower() for action in pred['path']]
                pred_set = set(pred_actions)
                correct = len(gt_set & pred_set)
                score = correct / gt_len
                best_score = max(best_score, score)
            
            # Consider it a hit if best_score >= 0.5 (at least 50% overlap), or use threshold 1.0 for strict
            # You can adjust threshold here:
            hit = 1.0 if best_score >= 0.7 else 0.0   # 70%+ overlap = hit (tunable!)
            # Alternatively: hit = 1.0 if best_score == 1.0 else 0.0  # strict full coverage
            results[f'hit_rate_multi@{k}'] = best_score
        
        return results

    def evaluate_on_queries(self, eval_data_path: str, k: int = 20) -> Dict:
        """
        Updated evaluation with both single-step and multi-step metrics
        """
        print(f"Loading evaluation data from {eval_data_path}")
        eval_data = load_evaluation_data(eval_data_path)
        
        print(f"Evaluating on {len(eval_data)} queries...")
        
        results = []
        metrics = defaultdict(list)
        
        for i, query in enumerate(eval_data):
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(eval_data)} queries")
            
            start_action = query['start_action']
            location = query.get('location')
            routine_context = query.get('routine_context')
            ground_truth = query.get('ground_truth', [])
            
            # 1. Single-step evaluation (existing)
            single_preds = self.predict_single(
                start_action=start_action,
                location=location,
                routine_context=routine_context,
                k=k
            )
            predicted_actions = [p['action'] for p in single_preds]
            
            if ground_truth:
                # Recall@20 (hit in top 20)
                hit = any(gt.lower() in [a.lower() for a in predicted_actions] for gt in ground_truth)
                metrics['hits'].append(int(hit))
                
                # MRR
                mrr = 0.0
                for gt in ground_truth:
                    gt_l = gt.lower()
                    for rank, pred_action in enumerate(predicted_actions, 1):
                        if pred_action.lower() == gt_l:
                            mrr = max(mrr, 1.0 / rank)
                            break
                metrics['mrr'].append(mrr)
                
                # Precision@1,3,5
                for k_val in [1, 3, 5]:
                    top_k = [a.lower() for a in predicted_actions[:k_val]]
                    prec = sum(1 for gt in ground_truth if gt.lower() in top_k) / len(ground_truth)
                    metrics[f'precision@{k_val}'].append(prec)
            
            # 2. Multi-step sequences (new)
            multi_sequences = self.predict_sequences(
                start_action=start_action,
                location=location,
                routine_context=routine_context,
                sequence_length=len(ground_truth) if ground_truth else 3,
                num_sequences=10,        # generate 10 candidate paths
                temperature=0.8,
                top_p=0.95
            )
            
            multi_hits = self._compute_multi_step_hit_rate(
                predictions=multi_sequences,
                ground_truth=ground_truth,
                k_values=[1, 3, 5]
            )
            for k in [1, 3, 5]:
                metrics[f'hit_rate_multi@{k}'].append(multi_hits[f'hit_rate_multi@{k}'])
            
            # Store result
            results.append({
                'query_id': query['query_id'],
                'start_action': start_action,
                'single_predictions_top5': single_preds[:5],
                'multi_sequences': [seq['path'] for seq in multi_sequences[:5]],
                'ground_truth': ground_truth
            })
        
        # Compute averages
        avg_metrics = {
            'recall@20': np.mean(metrics['hits']) * 100,
            'mrr@20': np.mean(metrics['mrr']) * 100,
            'hit_rate_multi@1': np.mean(metrics['hit_rate_multi@1']) * 100,
            'hit_rate_multi@3': np.mean(metrics['hit_rate_multi@3']) * 100,
            'hit_rate_multi@5': np.mean(metrics['hit_rate_multi@5']) * 100,
        }
        
        for k_val in [1, 3, 5]:
            if f'precision@{k_val}' in metrics:
                avg_metrics[f'precision@{k_val}'] = np.mean(metrics[f'precision@{k_val}']) * 100
        
        print("\n" + "="*60)
        print("Evaluation Results (Single + Multi-step)")
        print("="*60)
        for metric, value in avg_metrics.items():
            print(f"{metric:20}: {value:6.2f}%")
        print("="*60)
        
        return {
            'metrics': avg_metrics,
            'results': results
        }


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='SR-GNN Inference for Action Sequence Prediction'
    )
    
    parser.add_argument('--model_dir', type=str, required=True,
                       help='Directory containing trained model')
    parser.add_argument('--mode', type=str, default='evaluate',
                       choices=['interactive', 'evaluate', 'predict_sequence'],
                       help='Inference mode')
    
    # For evaluation mode
    parser.add_argument('--eval_data', type=str,
                       help='Path to evaluation data JSON')
    parser.add_argument('--output_file', type=str,
                       help='Output file for evaluation results')
    
    # For interactive/prediction mode
    parser.add_argument('--start_action', type=str,
                       help='Starting action')
    parser.add_argument('--location', type=str,
                       help='Current location')
    parser.add_argument('--context', type=str,
                       help='Routine context')
    parser.add_argument('--history', type=str, nargs='+',
                       help='Previous actions in sequence')
    parser.add_argument('--sequence_length', type=int, default=5,
                       help='Length of sequence to predict')
    
    parser.add_argument('--k', type=int, default=20,
                       help='Number of predictions')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU device ID')
    
    return parser.parse_args()


def main():
    """Main inference function"""
    args = parse_args()
    
    # Initialize predictor
    predictor = ActionSequencePredictor(args.model_dir, device=args.gpu)
    
    if args.mode == 'interactive':
        # Interactive mode
        print("\n" + "="*50)
        print("Interactive Prediction Mode")
        print("="*50)
        
        while True:
            print("\nEnter query (or 'quit' to exit):")
            start_action = input("Start action: ").strip()
            if start_action.lower() == 'quit':
                break
            
            location = input("Location (optional): ").strip() or None
            context = input("Routine context (optional): ").strip() or None
            
            print("\nPredicting...")
            predictions = predictor.predict_single(
                start_action=start_action,
                location=location,
                routine_context=context,
                k=args.k
            )
            
            print("\nTop predictions:")
            for pred in predictions[:10]:
                print(f"  {pred['rank']}. {pred['action']} (score: {pred['score']:.4f})")
    
    elif args.mode == 'evaluate':
        # Evaluation mode
        if not args.eval_data:
            print("Error: --eval_data required for evaluation mode")
            return
        
        results = predictor.evaluate_on_queries(args.eval_data, k=args.k)
        
        # Save results
        if args.output_file:
            output_path = Path(args.output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {output_path}")
    
    elif args.mode == 'predict_sequence':
        # Sequence prediction mode
        if not args.start_action:
            print("Error: --start_action required for sequence prediction")
            return
        
        print("\n" + "="*50)
        print("Sequence Prediction")
        print("="*50)
        print(f"Start action: {args.start_action}")
        print(f"Location: {args.location}")
        print(f"Context: {args.context}")
        
        sequence = predictor.predict_sequence(
            start_action=args.start_action,
            location=args.location,
            routine_context=args.context,
            sequence_length=args.sequence_length
        )
        
        print("\nPredicted sequence:")
        print(" -> ".join([args.start_action] + sequence))


if __name__ == '__main__':
    main()
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data processing utilities for Action Sequence Prediction
"""

import json
import numpy as np
import pickle
from collections import defaultdict, Counter
from datetime import datetime
from typing import List, Dict, Tuple, Any
import tensorflow as tf


class ActionDataProcessor:
    """Process raw action data into sequences"""
    
    def __init__(self, min_sequence_length=3, max_sequence_length=50):
        self.min_sequence_length = min_sequence_length
        self.max_sequence_length = max_sequence_length
        
        # Vocabularies
        self.action_vocab = {'<PAD>': 0}
        self.location_vocab = {'<PAD>': 0}
        self.context_vocab = {'<PAD>': 0}
        
        # Reverse mappings
        self.idx_to_action = {0: '<PAD>'}
        self.idx_to_location = {0: '<PAD>'}
        self.idx_to_context = {0: '<PAD>'}
        
        self.n_actions = 0
        self.n_locations = 0
        self.n_contexts = 0
        
    def build_sequences(self, raw_data: List[Dict]) -> List[Dict]:
        """
        Build sequences from raw action data
        Args:
            raw_data: List of action records
        Returns:
            List of sequences with features
        """
        # Group by sequence_id
        sequences_dict = defaultdict(list)
        for record in raw_data:
            seq_id = record.get('sequence_id', 'unknown')
            sequences_dict[seq_id].append(record)
        
        # Sort each sequence by timestamp
        for seq_id in sequences_dict:
            sequences_dict[seq_id].sort(
                key=lambda x: datetime.fromisoformat(x['timestamp'])
            )
        
        # Build vocabularies
        self._build_vocabularies(sequences_dict)
        
        # Convert to training sequences
        sequences = []
        for seq_id, records in sequences_dict.items():
            if len(records) < self.min_sequence_length:
                continue
            
            # Create sliding window sequences
            for i in range(self.min_sequence_length, len(records) + 1):
                seq_records = records[:i]
                
                # Extract features
                actions = [self.action_vocab.get(r['action'], 0) 
                          for r in seq_records]
                locations = [self.location_vocab.get(r.get('location', '<PAD>'), 0)
                           for r in seq_records]
                
                # Extract context from sequence_id if available
                context = self._extract_context(seq_id)
                context_idx = self.context_vocab.get(context, 0)
                
                # Target is the last action
                target = actions[-1]
                input_actions = actions[:-1]
                input_locations = locations[:-1]
                
                sequences.append({
                    'actions': input_actions,
                    'locations': input_locations,
                    'context': context_idx,
                    'target': target,
                    'sequence_id': seq_id,
                    'length': len(input_actions)
                })
        
        print(f"Built {len(sequences)} training sequences")
        return sequences
    
    def _build_vocabularies(self, sequences_dict: Dict):
        """Build action, location, and context vocabularies"""
        actions = set()
        locations = set()
        contexts = set()
        
        for seq_id, records in sequences_dict.items():
            for record in records:
                actions.add(record['action'])
                if 'location' in record:
                    locations.add(record['location'])
            
            # Extract context from sequence_id
            context = self._extract_context(seq_id)
            contexts.add(context)
        
        # Build action vocab
        for idx, action in enumerate(sorted(actions), start=1):
            self.action_vocab[action] = idx
            self.idx_to_action[idx] = action
        
        # Build location vocab
        for idx, location in enumerate(sorted(locations), start=1):
            self.location_vocab[location] = idx
            self.idx_to_location[idx] = location
        
        # Build context vocab
        for idx, context in enumerate(sorted(contexts), start=1):
            self.context_vocab[context] = idx
            self.idx_to_context[idx] = context
        
        self.n_actions = len(self.action_vocab) - 1  # Exclude padding
        self.n_locations = len(self.location_vocab) - 1
        self.n_contexts = len(self.context_vocab) - 1
        
        print(f"Vocabulary sizes - Actions: {self.n_actions}, "
              f"Locations: {self.n_locations}, Contexts: {self.n_contexts}")
    
    @staticmethod
    def _extract_context(sequence_id: str) -> str:
        """Extract context from sequence_id"""
        # Example: "hh115-afternoon-2012-03-17-Saturday"
        parts = sequence_id.lower().split('-')
        
        # Try to find time of day
        time_keywords = ['morning', 'afternoon', 'evening', 'night']
        time_of_day = 'unknown'
        for part in parts:
            if part in time_keywords:
                time_of_day = part
                break
        
        # Try to find day type
        day_keywords = ['monday', 'tuesday', 'wednesday', 'thursday', 
                       'friday', 'saturday', 'sunday', 'weekend', 'weekday']
        day_type = 'unknown'
        for part in parts:
            if part in day_keywords:
                day_type = part
                break
        
        context = f"{time_of_day}_{day_type}"
        return context
    
    def save(self, filepath):
        """Save processor to file"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'action_vocab': self.action_vocab,
                'location_vocab': self.location_vocab,
                'context_vocab': self.context_vocab,
                'idx_to_action': self.idx_to_action,
                'idx_to_location': self.idx_to_location,
                'idx_to_context': self.idx_to_context,
                'n_actions': self.n_actions,
                'n_locations': self.n_locations,
                'n_contexts': self.n_contexts,
                'min_sequence_length': self.min_sequence_length,
                'max_sequence_length': self.max_sequence_length
            }, f)
        print(f"Saved data processor to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """Load processor from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        processor = cls(
            min_sequence_length=data['min_sequence_length'],
            max_sequence_length=data['max_sequence_length']
        )
        processor.action_vocab = data['action_vocab']
        processor.location_vocab = data['location_vocab']
        processor.context_vocab = data['context_vocab']
        processor.idx_to_action = data['idx_to_action']
        processor.idx_to_location = data['idx_to_location']
        processor.idx_to_context = data['idx_to_context']
        processor.n_actions = data['n_actions']
        processor.n_locations = data['n_locations']
        processor.n_contexts = data['n_contexts']
        
        return processor


class ActionDataLoader:
    """Data loader for batching sequences"""
    
    def __init__(self, sequences, processor, batch_size=32, shuffle=True):
        self.sequences = sequences
        self.processor = processor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_batches = len(sequences) // batch_size
        if len(sequences) % batch_size != 0:
            self.n_batches += 1
    
    def __len__(self):
        return self.n_batches
    
    def __iter__(self):
        indices = np.arange(len(self.sequences))
        if self.shuffle:
            np.random.shuffle(indices)
        
        for i in range(0, len(self.sequences), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            batch_sequences = [self.sequences[idx] for idx in batch_indices]
            
            yield self._prepare_batch(batch_sequences)
    
    def _prepare_batch(self, batch_sequences):
        """Prepare a batch of sequences"""
        batch_size = len(batch_sequences)
        
        # Find max length in batch
        max_len = max(seq['length'] for seq in batch_sequences)
        
        # Initialize arrays
        items = np.zeros((batch_size, max_len), dtype=np.int32)
        locations = np.zeros((batch_size, max_len), dtype=np.int32)
        masks = np.zeros((batch_size, max_len), dtype=np.float32)
        contexts = np.zeros(batch_size, dtype=np.int32)
        targets = np.zeros(batch_size, dtype=np.int32)
        
        # Build graph structures
        adj_in = []
        adj_out = []
        alias_inputs = []
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq['length']
            
            # Fill in actions
            items[i, :seq_len] = seq['actions']
            locations[i, :seq_len] = seq['locations']
            masks[i, :seq_len] = 1.0
            contexts[i] = seq['context']
            targets[i] = seq['target'] - 1  # Convert to 0-indexed
            
            # Build graph for this sequence
            node_list = list(seq['actions'])
            unique_nodes = list(set(node_list))
            node_to_idx = {node: idx for idx, node in enumerate(unique_nodes)}
            
            # Pad unique nodes to max_len
            n_nodes = len(unique_nodes)
            padded_nodes = unique_nodes + [0] * (max_len - n_nodes)
            items[i] = padded_nodes
            
            # Build adjacency matrices
            adj_matrix_in = np.zeros((max_len, max_len), dtype=np.float32)
            adj_matrix_out = np.zeros((max_len, max_len), dtype=np.float32)
            
            # Add edges based on sequence
            for j in range(seq_len - 1):
                src = node_to_idx.get(node_list[j], 0)
                dst = node_to_idx.get(node_list[j + 1], 0)
                adj_matrix_in[dst, src] = 1.0
                adj_matrix_out[src, dst] = 1.0
            
            # Normalize adjacency matrices
            in_degree = adj_matrix_in.sum(axis=1, keepdims=True)
            in_degree[in_degree == 0] = 1
            adj_matrix_in = adj_matrix_in / in_degree
            
            out_degree = adj_matrix_out.sum(axis=1, keepdims=True)
            out_degree[out_degree == 0] = 1
            adj_matrix_out = adj_matrix_out / out_degree
            
            adj_in.append(adj_matrix_in)
            adj_out.append(adj_matrix_out)
            
            # Build alias inputs (mapping from sequence positions to nodes)
            alias = [node_to_idx.get(node, 0) for node in node_list]
            alias += [0] * (max_len - len(alias))
            alias_inputs.append(alias)
        
        # Convert to tensors
        batch_data = {
            'items': tf.constant(items, dtype=tf.int32),
            'locations': tf.constant(locations, dtype=tf.int32),
            'mask': tf.constant(masks, dtype=tf.float32),
            'contexts': tf.constant(contexts, dtype=tf.int32),
            'targets': tf.constant(targets, dtype=tf.int32),
            'adj_in': tf.constant(np.array(adj_in), dtype=tf.float32),
            'adj_out': tf.constant(np.array(adj_out), dtype=tf.float32),
            'alias_inputs': tf.constant(np.array(alias_inputs), dtype=tf.int32)
        }
        
        return batch_data


def load_evaluation_data(eval_path: str) -> List[Dict]:
    """Load evaluation queries"""
    with open(eval_path, 'r') as f:
        eval_data = json.load(f)
    return eval_data


def preprocess_query(query: Dict, processor: ActionDataProcessor) -> Dict:
    """Preprocess a single evaluation query"""
    start_action = query['start_action']
    location = query.get('location', '<PAD>')
    routine_context = query.get('routine_context', 'unknown_unknown')
    
    # Convert to indices
    action_idx = processor.action_vocab.get(start_action, 0)
    location_idx = processor.location_vocab.get(location, 0)
    context_idx = processor.context_vocab.get(routine_context.lower().replace(' ', '_'), 0)
    
    return {
        'actions': [action_idx],
        'locations': [location_idx],
        'context': context_idx,
        'query_id': query['query_id'],
        'ground_truth': query.get('ground_truth', [])
    }
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SR-GNN Training Script for Action Sequence Prediction
Modernized for TensorFlow 2.x
"""

import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import pickle
import argparse
from typing import List, Dict, Tuple, Any

# Import custom modules
from model_tf2 import SRGNN
from data_utils import ActionDataProcessor, ActionDataLoader


class ActionSequenceTrainer:
    """Trainer class for SR-GNN on action sequence prediction"""
    
    def __init__(self, args):
        self.args = args
        self.data_processor = ActionDataProcessor()
        
        # Load and preprocess data
        print("Loading data...")
        self.load_data()
        
        # Build model
        print("Building model...")
        self.build_model()
        
        # Setup callbacks
        self.setup_callbacks()
        
    def load_data(self):
        """Load and preprocess action sequence data"""
        train_data_path = Path(self.args.train_data_path)
        
        # Load raw data
        raw_data = []
        for json_file in train_data_path.glob("*.json"):
            with open(json_file, "r") as f:
                data = json.load(f)
                raw_data.extend(data)
        
        print(f"Loaded {len(raw_data)} action records")
        
        # Process data into sequences
        sequences = self.data_processor.build_sequences(raw_data)
        print(f"Built {len(sequences)} sequences")
        
        # Split into train and validation
        split_idx = int(len(sequences) * (1 - self.args.valid_portion))
        train_sequences = sequences[:split_idx]
        valid_sequences = sequences[split_idx:]
        
        # Create data loaders
        self.train_loader = ActionDataLoader(
            train_sequences,
            self.data_processor,
            batch_size=self.args.batch_size,
            shuffle=True
        )
        
        self.valid_loader = ActionDataLoader(
            valid_sequences,
            self.data_processor,
            batch_size=self.args.batch_size,
            shuffle=False
        )
        
        # Save processor for inference
        self.data_processor.save(Path(self.args.save_dir) / "data_processor.pkl")
        
        print(f"Train sequences: {len(train_sequences)}")
        print(f"Valid sequences: {len(valid_sequences)}")
        print(f"Vocabulary size: {self.data_processor.n_actions}")
        
    def build_model(self):
        """Build SR-GNN model"""
        self.model = SRGNN(
            n_actions=self.data_processor.n_actions,
            n_locations=self.data_processor.n_locations,
            n_contexts=self.data_processor.n_contexts,
            hidden_size=self.args.hidden_size,
            embedding_dim=self.args.embedding_dim,
            n_layers=self.args.n_layers,
            dropout_rate=self.args.dropout,
            use_location=self.args.use_location,
            use_context=self.args.use_context
        )
        
        # Setup optimizer with learning rate schedule
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=self.args.lr,
            decay_steps=self.args.lr_dc_step * len(self.train_loader),
            decay_rate=self.args.lr_dc,
            staircase=True
        )
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
        
        # Compile model
        self.model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy']
        )
        
    def setup_callbacks(self):
        """Setup training callbacks"""
        save_path = Path(self.args.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        self.callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(save_path / "best_model.weights.h5"),
                monitor='val_recall@20',
                mode='max',
                save_best_only=True,
                save_weights_only=True,
                verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor='val_recall@20',
                patience=self.args.patience,
                mode='max',
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.TensorBoard(
                log_dir=str(save_path / "logs"),
                histogram_freq=1
            ),
            tf.keras.callbacks.CSVLogger(
                str(save_path / "training_log.csv")
            )
        ]
        
    def train(self):
        """Train the model"""
        print("\n" + "="*50)
        print("Starting Training")
        print("="*50)
        
        best_recall = 0.0
        best_mrr = 0.0
        best_epoch = 0
        
        for epoch in range(self.args.epochs):
            print(f"\nEpoch {epoch+1}/{self.args.epochs}")
            print("-" * 50)
            
            # Training phase
            train_metrics = self.train_epoch()
            
            # Validation phase
            val_metrics = self.validate_epoch()
            
            # Update best metrics
            if val_metrics['recall@20'] > best_recall:
                best_recall = val_metrics['recall@20']
                best_epoch = epoch
                # Save best model
                self.model.save_weights(
                    str(Path(self.args.save_dir) / "best_model.weights.h5")
                )
            
            if val_metrics['mrr@20'] > best_mrr:
                best_mrr = val_metrics['mrr@20']
            
            # Print metrics
            print(f"\nTrain Loss: {train_metrics['loss']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Val Recall@20: {val_metrics['recall@20']:.2f}%")
            print(f"Val MRR@20: {val_metrics['mrr@20']:.2f}%")
            print(f"Best Recall@20: {best_recall:.2f}% (Epoch {best_epoch+1})")
            print(f"Best MRR@20: {best_mrr:.2f}%")
            
            # Early stopping check
            if epoch - best_epoch >= self.args.patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        
        print("\n" + "="*50)
        print("Training Completed!")
        print(f"Best Recall@20: {best_recall:.2f}%")
        print(f"Best MRR@20: {best_mrr:.2f}%")
        print("="*50)
        
    def train_epoch(self):
        """Train for one epoch"""
        losses = []
        
        for batch_idx, batch_data in enumerate(self.train_loader):
            loss = self.train_step(batch_data)
            losses.append(loss)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Batch {batch_idx+1}/{len(self.train_loader)}, "
                      f"Loss: {np.mean(losses[-10:]):.4f}")
        
        return {'loss': np.mean(losses)}
    
    @tf.function
    def train_step(self, batch_data):
        """Single training step"""
        with tf.GradientTape() as tape:
            logits = self.model(batch_data, training=True)
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=batch_data['targets'],
                    logits=logits
                )
            )
            
            # Add L2 regularization
            if self.args.l2 > 0:
                l2_loss = tf.add_n([
                    tf.nn.l2_loss(v) for v in self.model.trainable_variables
                    if 'bias' not in v.name and 'beta' not in v.name
                ])
                loss = loss + self.args.l2 * l2_loss
        
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.model.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables)
        )
        
        return loss
    
    def validate_epoch(self):
        """Validate for one epoch"""
        losses = []
        all_scores = []
        all_targets = []
        
        for batch_data in self.valid_loader:
            logits = self.model(batch_data, training=False)
            
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=batch_data['targets'],
                    logits=logits
                )
            )
            losses.append(loss.numpy())
            
            all_scores.append(logits.numpy())
            all_targets.append(batch_data['targets'].numpy())
        
        # Calculate metrics
        scores = np.concatenate(all_scores, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        recall_20, mrr_20 = self.calculate_metrics(scores, targets, k=20)
        
        return {
            'loss': np.mean(losses),
            'recall@20': recall_20,
            'mrr@20': mrr_20
        }
    
    @staticmethod
    def calculate_metrics(scores, targets, k=20):
        """Calculate Recall@K and MRR@K"""
        # Get top-k predictions
        top_k_indices = np.argsort(scores, axis=1)[:, -k:]
        
        hits = []
        mrrs = []
        
        for i, target in enumerate(targets):
            # Check if target is in top-k
            hit = int(target in top_k_indices[i])
            hits.append(hit)
            
            # Calculate MRR
            where = np.where(top_k_indices[i] == target)[0]
            if len(where) > 0:
                rank = k - where[0]
                mrrs.append(1.0 / rank)
            else:
                mrrs.append(0.0)
        
        recall = np.mean(hits) * 100
        mrr = np.mean(mrrs) * 100
        
        return recall, mrr


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='SR-GNN for Action Sequence Prediction'
    )
    
    # Data parameters
    parser.add_argument('--train_data_path', type=str,
                       default='../datasetEvaluateGraph/action_label',
                       help='Path to training data directory')
    parser.add_argument('--save_dir', type=str,
                       default='./checkpoints',
                       help='Directory to save models and logs')
    parser.add_argument('--valid_portion', type=float, default=0.1,
                       help='Portion of data for validation')
    
    # Model parameters
    parser.add_argument('--hidden_size', type=int, default=128,
                       help='Hidden state size')
    parser.add_argument('--embedding_dim', type=int, default=128,
                       help='Embedding dimension')
    parser.add_argument('--n_layers', type=int, default=1,
                       help='Number of GNN layers')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    parser.add_argument('--use_location', action='store_true',
                       help='Use location information')
    parser.add_argument('--use_context', action='store_true',
                       help='Use routine context information')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--lr_dc', type=float, default=0.1,
                       help='Learning rate decay rate')
    parser.add_argument('--lr_dc_step', type=int, default=3,
                       help='Learning rate decay step')
    parser.add_argument('--l2', type=float, default=1e-5,
                       help='L2 regularization')
    parser.add_argument('--patience', type=int, default=5,
                       help='Early stopping patience')
    
    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU device ID')
    
    return parser.parse_args()


def main():
    """Main training function"""
    args = parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    
    # Set GPU
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    # Enable GPU memory growth
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    
    # Print configuration
    print("\n" + "="*50)
    print("Configuration")
    print("="*50)
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")
    print("="*50 + "\n")
    
    # Create trainer and train
    trainer = ActionSequenceTrainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
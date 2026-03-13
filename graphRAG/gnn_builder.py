import argparse
import os
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.nn import GatedGraphConv

class GGNNSequencePredictor(nn.Module):
    """Improved Gated Graph Neural Network for next action prediction"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input projection with layer norm
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # GGNN layers with dropout
        self.ggnn = GatedGraphConv(hidden_dim, num_layers)
        self.gnn_dropout = nn.Dropout(0.2)
        
        # Output layers with deeper network
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc4 = nn.Linear(hidden_dim // 2, output_dim)
        self.dropout = nn.Dropout(0.3)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim // 2)
        
    def forward(self, x, edge_index, edge_weight=None):
        # Project and normalize
        x = self.input_proj(x)
        x = self.input_norm(x)
        x = F.relu(x)
        
        # Apply GGNN with dropout
        x_gnn = self.ggnn(x, edge_index)
        x_gnn = self.gnn_dropout(x_gnn)
        
        # Residual connection
        x = x + x_gnn
        
        # Prediction head with additional layer
        x = self.fc1(x)
        x = self.norm1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.norm2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc3(x)
        x = self.norm3(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc4(x)
        
        return x


class ActionGraphBuilder:
    """Builds improved graph from action sequences"""
    
    def __init__(self, data_dir, generalize_routine=True, add_skip_connections=True):
        self.data_dir = Path(data_dir)
        self.generalize_routine = generalize_routine
        self.add_skip_connections = add_skip_connections
        
        # Vocabularies
        self.action_to_id = {}
        self.id_to_action = {}
        self.location_to_id = {}
        self.sensor_to_id = {}
        self.routine_to_id = {}  # NEW: routine context mapping
        self.id_to_routine = {}
        
        # Graph data
        self.sequences = defaultdict(list)
        self.node_features = []
        self.sequence_node_map = {}  # Maps sequence_id to list of node indices
        
    def load_json_logs(self):
        """Load and parse all JSON logs"""
        logs = []
        
        for json_file in self.data_dir.glob("*.json"):
            with open(json_file, 'r') as f:
                try:
                    data = json.load(f)
                    if isinstance(data, list):
                        logs.extend(data)
                    else:
                        logs.append(data)
                except json.JSONDecodeError:
                    print(f"Error reading {json_file}")
        
        # Sort by sequence_id and timestamp
        logs.sort(key=lambda x: (x['sequence_id'], x['timestamp']))
        
        return logs
    
    def extract_routine_context(self, seq_id):
        """Extract routine context (e.g., 'Morning Weekday', 'Night Weekend')"""
        try:
            parts = seq_id.split('-')
            if len(parts) >= 5:
                session = parts[1].capitalize()  # morning/night/evening
                day_of_week = parts[-1]
                
                # Weekday vs Weekend
                weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
                day_type = 'Weekday' if day_of_week in weekdays else 'Weekend'
                
                return f"{session} {day_type}"
        except:
            pass
        
        return "Unknown"
    
    def generalize_sequence_id(self, seq_id):
        """Generalize sequence ID to weekday/weekend"""
        if not self.generalize_routine:
            return seq_id
        
        return self.extract_routine_context(seq_id)
    
    def encode_time_features(self, timestamp_str):
        """Encode timestamp as sin/cos features"""
        try:
            dt = datetime.fromisoformat(timestamp_str)
            hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
            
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
    
    def compute_time_delta(self, timestamp1, timestamp2):
        """Compute time difference in minutes"""
        try:
            dt1 = datetime.fromisoformat(timestamp1)
            dt2 = datetime.fromisoformat(timestamp2)
            delta = (dt2 - dt1).total_seconds() / 60.0
            return delta
        except:
            return 0.0
    
    def build_vocabularies(self, logs):
        """Build action, location, sensor, and routine vocabularies"""
        actions = set()
        locations = set()
        sensors = set()
        routines = set()
        
        for log in logs:
            actions.add(log['action'])
            locations.add(log['location'])
            sensors.update(log.get('sensors', []))
            # Extract routine context from sequence_id
            routine_context = self.extract_routine_context(log['sequence_id'])
            routines.add(routine_context)
        
        # Create mappings
        self.action_to_id = {a: i for i, a in enumerate(sorted(actions))}
        self.id_to_action = {i: a for a, i in self.action_to_id.items()}
        self.location_to_id = {l: i for i, l in enumerate(sorted(locations))}
        self.sensor_to_id = {s: i for i, s in enumerate(sorted(sensors))}
        self.routine_to_id = {r: i for i, r in enumerate(sorted(routines))}
        self.id_to_routine = {i: r for r, i in self.routine_to_id.items()}
        
        print(f"Vocabulary: {len(self.action_to_id)} actions, "
              f"{len(self.location_to_id)} locations, "
              f"{len(self.sensor_to_id)} sensors, "
              f"{len(self.routine_to_id)} routine contexts")
        print(f"Routine contexts: {sorted(routines)}")
    
    def create_node_features(self, log, prev_log=None):
        """Create enhanced feature vector for a node"""
        # Action one-hot
        action_vec = [0.0] * len(self.action_to_id)
        action_vec[self.action_to_id[log['action']]] = 1.0
        
        # Time features (hour + day of week)
        time_features = self.encode_time_features(log['timestamp'])
        
        # Location one-hot
        location_vec = [0.0] * len(self.location_to_id)
        location_vec[self.location_to_id[log['location']]] = 1.0
        
        # NEW: Routine context one-hot (e.g., "Morning Weekday")
        routine_context = self.extract_routine_context(log['sequence_id'])
        routine_vec = [0.0] * len(self.routine_to_id)
        if routine_context in self.routine_to_id:
            routine_vec[self.routine_to_id[routine_context]] = 1.0
        
        # Time delta from previous action
        if prev_log:
            time_delta = self.compute_time_delta(prev_log['timestamp'], log['timestamp'])
            time_delta_norm = np.log1p(time_delta) / np.log1p(360.0)
        else:
            time_delta_norm = 0.0
        
        # Concatenate all features: action + time + location + routine_context
        features = action_vec + time_features + location_vec + routine_vec
        
        return features
    
    def build_graph(self):
        """Build the improved graph from logs"""
        logs = self.load_json_logs()
        
        if not logs:
            raise ValueError(f"No logs found in {self.data_dir}")
        
        # Build vocabularies
        self.build_vocabularies(logs)
        
        # Group by sequence
        for log in logs:
            seq_id = self.generalize_sequence_id(log['sequence_id'])
            self.sequences[seq_id].append(log)
        
        # Build transitions and features
        node_id = 0
        node_to_action = []
        edge_list = []
        edge_weights = []
        valid_mask = []  # Mask for nodes that have valid next action
        
        for seq_id, seq_logs in self.sequences.items():
            seq_node_ids = []
            
            # Create nodes
            for i, log in enumerate(seq_logs):
                prev_log = seq_logs[i - 1] if i > 0 else None
                features = self.create_node_features(log, prev_log)
                self.node_features.append(features)
                
                # Placeholder label (will be updated for valid nodes)
                node_to_action.append(0)
                seq_node_ids.append(node_id)
                node_id += 1
            
            self.sequence_node_map[seq_id] = seq_node_ids
            
            # Create edges and labels
            for i in range(len(seq_node_ids) - 1):
                src = seq_node_ids[i]
                dst = seq_node_ids[i + 1]
                
                # Sequential edge (bidirectional)
                edge_list.append([src, dst])
                edge_weights.append(1.0)
                edge_list.append([dst, src])
                edge_weights.append(1.0)
                
                # Label: current node predicts next action
                node_to_action[src] = self.action_to_id[seq_logs[i + 1]['action']]
                valid_mask.append(src)
                
                # Add skip connections (look ahead/back 2 steps)
                if self.add_skip_connections and i < len(seq_node_ids) - 2:
                    skip_dst = seq_node_ids[i + 2]
                    edge_list.append([src, skip_dst])
                    edge_weights.append(0.5)  # Lower weight for skip connections
                    edge_list.append([skip_dst, src])
                    edge_weights.append(0.5)
        
        # Add cross-sequence edges for similar patterns
        self._add_pattern_edges(edge_list, edge_weights)
        
        # Convert to tensors
        x = torch.tensor(self.node_features, dtype=torch.float)
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)
        y = torch.tensor(node_to_action, dtype=torch.long)
        
        # Create mask for valid prediction nodes (exclude last node of each sequence)
        valid_mask_tensor = torch.zeros(x.shape[0], dtype=torch.bool)
        valid_mask_tensor[valid_mask] = True
        
        print(f"Graph: {x.shape[0]} nodes, {edge_index.shape[1]} edges")
        print(f"Valid prediction nodes: {valid_mask_tensor.sum().item()}")
        
        data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y)
        data.valid_mask = valid_mask_tensor
        
        return data
    
    def _add_pattern_edges(self, edge_list, edge_weights, max_connections=2):
        """Add edges between nodes with same action-location patterns"""
        # Group nodes by (action, location)
        pattern_nodes = defaultdict(list)
        
        for node_idx, features in enumerate(self.node_features):
            # Extract action and location from one-hot encoding
            action_idx = np.argmax(features[:len(self.action_to_id)])
            location_start = len(self.action_to_id) + 4  # After action + time features
            location_end = location_start + len(self.location_to_id)
            location_idx = np.argmax(features[location_start:location_end])
            
            pattern = (action_idx, location_idx)
            pattern_nodes[pattern].append(node_idx)
        
        # Connect nodes with same pattern (limit connections to avoid too many edges)
        for pattern, nodes in pattern_nodes.items():
            if len(nodes) > 1:
                for i, src in enumerate(nodes):
                    # Connect to a few random nodes with same pattern
                    other_nodes = [n for n in nodes if n != src]
                    targets = random.sample(other_nodes, min(max_connections, len(other_nodes)))
                    for dst in targets:
                        edge_list.append([src, dst])
                        edge_weights.append(0.3)  # Low weight for pattern edges
                        edge_list.append([dst, src])
                        edge_weights.append(0.3)

    def split_data(self, data, train_ratio=0.8, seed=42):
        """Split data by sequences for proper train/validation split"""
        random.seed(seed)
        
        seq_ids = list(self.sequences.keys())
        random.shuffle(seq_ids)
        
        split_idx = int(len(seq_ids) * train_ratio)
        train_seqs = set(seq_ids[:split_idx])
        val_seqs = set(seq_ids[split_idx:])
        
        # Create masks
        train_mask = torch.zeros(data.x.shape[0], dtype=torch.bool)
        val_mask = torch.zeros(data.x.shape[0], dtype=torch.bool)
        
        for seq_id, node_ids in self.sequence_node_map.items():
            if seq_id in train_seqs:
                train_mask[node_ids] = True
            else:
                val_mask[node_ids] = True
        
        # Combine with valid mask (only nodes that have next action)
        train_mask = train_mask & data.valid_mask
        val_mask = val_mask & data.valid_mask
        
        print(f"\nData split:")
        print(f"  Train sequences: {len(train_seqs)}, nodes: {train_mask.sum().item()}")
        print(f"  Val sequences: {len(val_seqs)}, nodes: {val_mask.sum().item()}")
        
        return train_mask, val_mask

def train_model(data, model, optimizer, criterion, train_mask):
    """Train for one epoch"""
    model.train()
    optimizer.zero_grad()
    
    out = model(data.x, data.edge_index, data.edge_weight)
    loss = criterion(out[train_mask], data.y[train_mask])
    
    loss.backward()
    optimizer.step()
    
    # Calculate accuracy
    pred = out[train_mask].argmax(dim=1)
    correct = (pred == data.y[train_mask]).sum().item()
    acc = correct / train_mask.sum().item()
    
    return loss.item(), acc

def compute_class_weights(y, train_mask):
    """Compute class weights for imbalanced classes"""
    train_labels = y[train_mask]
    class_counts = torch.bincount(train_labels)
    class_weights = 1.0 / class_counts.float()
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    return class_weights


def evaluate_model(data, model, val_mask, builder=None, detailed=False):
    """Evaluate model with optional detailed analysis"""
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index, data.edge_weight)
        pred = out[val_mask].argmax(dim=1)
        true_labels = data.y[val_mask]
        correct = (pred == true_labels).sum().item()
        acc = correct / val_mask.sum().item()
        
        # Detailed per-action analysis
        if detailed and builder:
            print("\n=== Detailed Per-Action Accuracy ===")
            for action_id, action_name in sorted(builder.id_to_action.items()):
                mask = true_labels == action_id
                if mask.sum() > 0:
                    action_correct = (pred[mask] == true_labels[mask]).sum().item()
                    action_acc = action_correct / mask.sum().item()
                    print(f"  {action_name:20s}: {action_acc:.3f} ({mask.sum():3d} samples)")
            
            # Top-k accuracy
            top3_correct = 0
            top5_correct = 0
            for i in range(len(true_labels)):
                true_label = true_labels[i].item()
                top_preds = out[val_mask][i].topk(5).indices.tolist()
                if true_label in top_preds[:3]:
                    top3_correct += 1
                if true_label in top_preds[:5]:
                    top5_correct += 1
            
            print(f"\n  Top-1 Accuracy: {acc:.4f}")
            print(f"  Top-3 Accuracy: {top3_correct / len(true_labels):.4f}")
            print(f"  Top-5 Accuracy: {top5_correct / len(true_labels):.4f}")
    
    return acc


def main():
    parser = argparse.ArgumentParser(description='Train improved GNN for sequence prediction')
    parser.add_argument('--data_dir', type=str, default='../datasetEvaluateGraph/action_label/', 
                        help='Directory with JSON logs')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of GGNN layers')
    parser.add_argument('--generalize', action='store_true', 
                        help='Generalize routines to weekday/weekend')
    parser.add_argument('--skip_connections', action='store_true', 
                        help='Add skip connections in sequences')
    parser.add_argument('--train_ratio', type=float, default=0.8, 
                        help='Ratio of data for training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seeds
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directories
    os.makedirs('gnn_model', exist_ok=True)
    
    print("Building improved graph from logs...")
    builder = ActionGraphBuilder(args.data_dir, 
                                 generalize_routine=args.generalize,
                                 add_skip_connections=args.skip_connections)
    data = builder.build_graph()
    
    # Split data
    train_mask, val_mask = builder.split_data(data, args.train_ratio, args.seed)
    
    # Compute class weights
    class_weights = compute_class_weights(data.y, train_mask)
    
    # Model parameters
    input_dim = data.x.shape[1]
    output_dim = len(builder.action_to_id)
    
    print(f"\nModel parameters:")
    print(f"  Input dim: {input_dim}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Output dim: {output_dim}")
    print(f"  Num layers: {args.num_layers}")
    
    # Initialize model
    model = GGNNSequencePredictor(input_dim, args.hidden_dim, output_dim, args.num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=20)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_acc = 0.0
    patience = 100
    patience_counter = 0
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_model(data, model, optimizer, criterion, train_mask)
        val_acc = evaluate_model(data, model, val_mask)
        
        # Step scheduler based on val acc
        scheduler.step(val_acc)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{args.epochs} - "
                  f"Loss: {train_loss:.4f}, "
                  f"Train Acc: {train_acc:.4f}, "
                  f"Val Acc: {val_acc:.4f}")
        
        # Save best model based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_dim': input_dim,
                'hidden_dim': args.hidden_dim,
                'output_dim': output_dim,
                'num_layers': args.num_layers,
                'best_val_acc': best_val_acc,
                'epoch': epoch
            }, 'gnn_model/gnn_model.pt')
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    # Final detailed evaluation
    checkpoint = torch.load('gnn_model/gnn_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    print("\n=== Final Validation Performance ===")
    evaluate_model(data, model, val_mask, builder=builder, detailed=True)
    
    # Save embeddings
    model.eval()
    with torch.no_grad():
        embeddings = model.input_proj(data.x)
        embeddings = model.ggnn(embeddings, data.edge_index)
        torch.save(embeddings, 'gnn_model/node_vectors.pt')
    
    # Save all mappings including routine context
    with open('gnn_model/action_index.json', 'w') as f:
        json.dump({
            'action_to_id': builder.action_to_id,
            'id_to_action': builder.id_to_action,
            'location_to_id': builder.location_to_id,
            'sensor_to_id': builder.sensor_to_id,
            'routine_to_id': builder.routine_to_id,
            'id_to_routine': builder.id_to_routine,
        }, f, indent=2)
    
    print("\nModel, embeddings, and mappings saved!")


if __name__ == '__main__':
    main()
import json
import re
from datetime import datetime
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict, Counter
import numpy as np
from dataclasses import dataclass, field
import hashlib
import networkx as nx
import matplotlib.pyplot as plt
import openai
import os
from sentence_transformers import SentenceTransformer
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

@dataclass
class ActivityNode:
    """Represents an activity in the knowledge graph"""
    canonical_name: str
    synonyms: Set[str] = field(default_factory=set)
    embeddings: Optional[np.ndarray] = None
    locations: Set[str] = field(default_factory=set)
    avg_duration: float = 0.0
    frequency: int = 0

@dataclass
class RoutineContextNode:
    """Represents a routine context (Morning, Evening, etc.)"""
    name: str
    activity_nodes: Set[str] = field(default_factory=set)
    
@dataclass
class Edge:
    """Represents a connection between activities"""
    from_activity: str
    to_activity: str
    weight_global: float = 0.0
    weight_by_routine: Dict[str, float] = field(default_factory=dict)
    transition_count: int = 0

class GraphRAGBuilder:
    """Builds a knowledge graph from routine JSON data"""
    
    def __init__(self):
        self.activity_nodes: Dict[str, ActivityNode] = {}
        self.routine_nodes: Dict[str, RoutineContextNode] = {}
        self.edges: Dict[Tuple[str, str], Edge] = {}
        self.sequence_data: Dict[str, List[Dict]] = defaultdict(list)
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
    def canonicalize_action(self, action: str, use_ai: bool = False) -> str:
        """
        Canonicalize action names.
        
        Args:
            action (str): The raw action name.
            use_ai (bool): Whether to use AI (OpenAI API) for normalization if no synonym is found.
        
        Returns:
            str: The standardized action name.
        """
        # Remove underscores and convert to title case
        canonical = action.replace('_', ' ').title()

        # Common synonyms mapping
        synonym_map = {
            'Brush Teeth': 'Brushing Teeth'
        }

        # Rule-based synonym check
        if canonical in synonym_map:
            return synonym_map[canonical]

        # If not using AI, just return the original (canonical)
        if not use_ai:
            return canonical

        # Try AI-based canonicalization
        try:
            prompt = (
                "Convert the following action description into a standardized present participle form "
                "(e.g., 'Brush Teeth' -> 'Brushing Teeth'). Return only the standardized action name.\n"
                f"Action: {canonical}"
            )

            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that standardizes action names into present participle form."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=50,
                temperature=0.1
            )

            standardized_action = response.choices[0].message.content.strip()
            return standardized_action if standardized_action else canonical
        except Exception as e:
            print(f"Error in canonicalizing action '{action}': {e}")
            return canonical

    
    def extract_routine_context(self, sequence_id: str, timestamp: str) -> str:
        """
        Extract routine context from sequence_id and timestamp.
        """
        # Parse sequence_id for routine type
        if 'morning' in sequence_id.lower():
            base_routine = 'Morning'
        elif 'evening' in sequence_id.lower():
            base_routine = 'Evening'
        elif 'afternoon' in sequence_id.lower():
            base_routine = 'Afternoon'
        elif 'night' in sequence_id.lower():
            base_routine = 'Night'
        else:
            # Extract from timestamp
            try:
                dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                hour = dt.hour
                if 5 <= hour < 12:
                    base_routine = 'Morning'
                elif 12 <= hour < 17:
                    base_routine = 'Afternoon'
                elif 17 <= hour < 21:
                    base_routine = 'Evening'
                else:
                    base_routine = 'Night'
            except ValueError:
                base_routine = 'Unknown'
        
        # Determine if weekday or weekend
        try:
            dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            is_weekend = dt.weekday() >= 5
            day_type = 'Weekend' if is_weekend else 'Weekday'
        except ValueError:
            day_type = 'Unknown'
        
        return f"{base_routine} {day_type}"
    
    def parse_duration(self, duration_str: str) -> float:
        """Convert duration string to minutes"""
        if isinstance(duration_str, (int, float)):
            return float(duration_str)
        
        duration_str = duration_str.lower()
        if 'minute' in duration_str:
            return float(re.findall(r'\d+', duration_str)[0])
        elif 'hour' in duration_str:
            return float(re.findall(r'\d+', duration_str)[0]) * 60
        else:
            # Try to extract number
            numbers = re.findall(r'\d+', duration_str)
            return float(numbers[0]) if numbers else 5.0
    
    def add_activity_node(self, action: str, location: str, duration: float):
        """Add or update an activity node"""
        canonical_name = self.canonicalize_action(action)
        
        if canonical_name not in self.activity_nodes:
            self.activity_nodes[canonical_name] = ActivityNode(
                canonical_name=canonical_name,
                synonyms={action}
            )
        
        node = self.activity_nodes[canonical_name]
        node.synonyms.add(action)
        node.locations.add(location)
        node.frequency += 1
        
        # Update average duration
        total_duration = node.avg_duration * (node.frequency - 1) + duration
        node.avg_duration = total_duration / node.frequency
    
    def add_routine_node(self, routine_name: str, activity: str):
        """Add or update a routine context node"""
        if routine_name not in self.routine_nodes:
            self.routine_nodes[routine_name] = RoutineContextNode(name=routine_name)
        
        canonical_activity = self.canonicalize_action(activity)
        self.routine_nodes[routine_name].activity_nodes.add(canonical_activity)
    
    def add_edge(self, from_activity: str, to_activity: str, routine: str):
        """Add or update an edge between activities"""
        from_canonical = self.canonicalize_action(from_activity)
        to_canonical = self.canonicalize_action(to_activity)
        edge_key = (from_canonical, to_canonical)
        
        if edge_key not in self.edges:
            self.edges[edge_key] = Edge(
                from_activity=from_canonical,
                to_activity=to_canonical
            )
        
        edge = self.edges[edge_key]
        edge.transition_count += 1
        
        # Update routine-specific weight
        if routine not in edge.weight_by_routine:
            edge.weight_by_routine[routine] = 0
        edge.weight_by_routine[routine] += 1
    
    def calculate_edge_weights(self):
        """Calculate normalized weights for all edges, conditional on from_activity"""
        # Global: per from_activity totals
        from_totals = defaultdict(int)
        for edge in self.edges.values():
            from_totals[edge.from_activity] += edge.transition_count
        
        for edge in self.edges.values():
            total = from_totals[edge.from_activity]
            edge.weight_global = edge.transition_count / total if total > 0 else 0
        
        # Routine-specific: per routine, per from_activity totals
        routine_from_totals = defaultdict(lambda: defaultdict(int))
        for edge in self.edges.values():
            for routine, count in edge.weight_by_routine.items():
                routine_from_totals[routine][edge.from_activity] += count
        
        for edge in self.edges.values():
            for routine, count in edge.weight_by_routine.items():
                total = routine_from_totals[routine][edge.from_activity]
                edge.weight_by_routine[routine] = count / total if total > 0 else 0

    
    def get_embedding(self, text: str) -> np.ndarray:
        """Generate semantic embeddings using SentenceTransformer."""
        try:
            embedding = self.embedding_model.encode(text, convert_to_numpy=True)
            return embedding / np.linalg.norm(embedding)  # Normalize
        except Exception as e:
            print(f"Error generating embedding for '{text}': {e}")
            # Fallback to random (but normalized) if encoding fails
            np.random.seed(42)
            return np.random.randn(384) / np.linalg.norm(np.random.randn(384))
    
    def build_graph(self, routine_data: List[Dict]) -> Dict:
        """
        Main method to build the knowledge graph from routine data
        """
        print("🏗️ Building Knowledge Graph...")
        
        # Group by sequence_id
        for event in routine_data:
            sequence_id = event['sequence_id']
            self.sequence_data[sequence_id].append(event)
        
        # Sort each sequence by timestamp
        for sequence_id in self.sequence_data:
            self.sequence_data[sequence_id].sort(key=lambda x: x['timestamp'])
        
        # Process each sequence
        for sequence_id, events in self.sequence_data.items():
            print(f"Processing sequence: {sequence_id}")
            
            for i, event in enumerate(events):
                action = event['action']
                location = event['location']
                duration = self.parse_duration(event['duration'])
                routine_context = self.extract_routine_context(sequence_id, event['timestamp'])
                
                # Add activity node
                self.add_activity_node(action, location, duration)
                
                # Add routine context node
                self.add_routine_node(routine_context, action)
                
                # Add edge to next activity
                if i < len(events) - 1:
                    next_event = events[i + 1]
                    self.add_edge(action, next_event['action'], routine_context)
        
        # Calculate weights
        self.calculate_edge_weights()
        
        # Generate embeddings for all activities
        for activity_name, node in self.activity_nodes.items():
            node.embeddings = self.get_embedding(activity_name)
        
        print(f"✅ Graph built with {len(self.activity_nodes)} activities, {len(self.routine_nodes)} routines, {len(self.edges)} edges")
        
        return self.export_graph()
    
    def export_graph(self) -> Dict:
        """Export the built graph for the retriever"""
        return {
            'activity_nodes': {
                name: {
                    'canonical_name': node.canonical_name,
                    'synonyms': list(node.synonyms),
                    'embeddings': node.embeddings.tolist() if node.embeddings is not None else None,
                    'locations': list(node.locations),
                    'avg_duration': node.avg_duration,
                    'frequency': node.frequency
                } for name, node in self.activity_nodes.items()
            },
            'routine_nodes': {
                name: {
                    'name': node.name,
                    'activity_nodes': list(node.activity_nodes)
                } for name, node in self.routine_nodes.items()
            },
            'edges': {
                f"{edge.from_activity}→{edge.to_activity}": {
                    'from_activity': edge.from_activity,
                    'to_activity': edge.to_activity,
                    'weight_global': edge.weight_global,
                    'weight_by_routine': edge.weight_by_routine,
                    'transition_count': edge.transition_count
                } for edge in self.edges.values()
            }
        }
    

def visualize_knowledge_graph(graph_data: Dict, figsize: tuple = (12, 8), node_size: int = 500, font_size: int = 10):
    """
    Visualize the knowledge graph with prominent arrows to show sequence direction.
    
    Parameters:
    - graph_data: Dict, the exported graph from GraphRAGBuilder
    - figsize: tuple, figure size for the plot (width, height)
    - node_size: int, size of the nodes
    - font_size: int, size of the node labels
    """
    # Create a directed graph
    G = nx.DiGraph()
    
    # Add activity nodes
    for name, data in graph_data['activity_nodes'].items():
        G.add_node(name, type='activity', frequency=data['frequency'], avg_duration=data['avg_duration'])
    
    # Add routine context nodes
    for name, data in graph_data['routine_nodes'].items():
        G.add_node(name, type='routine', activities=len(data['activity_nodes']))
    
    # Add edges between activities (for sequences)
    for edge_key, edge_data in graph_data['edges'].items():
        from_activity = edge_data['from_activity']
        to_activity = edge_data['to_activity']
        weight = edge_data['weight_global']
        G.add_edge(from_activity, to_activity, weight=weight, edge_type='activity')
    
    # Add edges between routine nodes and their activities
    for routine_name, routine_data in graph_data['routine_nodes'].items():
        for activity in routine_data['activity_nodes']:
            if activity in G.nodes:
                G.add_edge(routine_name, activity, weight=0.1, edge_type='routine')  # Light weight for routine-activity
    
    # Set up the plot
    plt.figure(figsize=figsize)
    
    # Define layout
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    
    # Draw nodes with different colors for activity and routine nodes
    activity_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'activity']
    routine_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'routine']
    
    nx.draw_networkx_nodes(G, pos, nodelist=activity_nodes, node_color='lightblue', 
                          node_size=node_size, label='Activities')
    nx.draw_networkx_nodes(G, pos, nodelist=routine_nodes, node_color='lightgreen', 
                          node_size=node_size, label='Routines')
    
    # Draw edges with different styles for activity transitions and routine-activity connections
    activity_edges = [(u, v) for u, v, d in G.edges(data=True) if d['edge_type'] == 'activity']
    routine_edges = [(u, v) for u, v, d in G.edges(data=True) if d['edge_type'] == 'routine']
    
    # Draw activity edges with thicker, darker arrows for sequence
    activity_weights = [G[u][v]['weight'] * 6 for u, v in activity_edges]  # Increased scaling for visibility
    nx.draw_networkx_edges(G, pos, edgelist=activity_edges, width=activity_weights, 
                          edge_color='darkblue', arrows=True, arrowsize=20, 
                          arrowstyle='->', connectionstyle='arc3,rad=0.1')
    
    # Draw routine edges with thinner, dashed arrows
    routine_weights = [G[u][v]['weight'] * 3 for u, v in routine_edges]
    nx.draw_networkx_edges(G, pos, edgelist=routine_edges, width=routine_weights, 
                          edge_color='gray', style='dashed', arrows=True, arrowsize=15, 
                          arrowstyle='->')
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=font_size, font_weight='bold')
    
    # Add legend and title
    plt.legend(scatterpoints=1)
    plt.title("Knowledge Graph Visualization with Sequence Arrows", fontsize=14, fontweight='bold')
    
    # Show the plot
    plt.axis('off')  # Hide axes
    plt.tight_layout()
    plt.show()

# Example usage and test
if __name__ == "__main__":
    # Sample routine data
    sample_data = [
        # Morning Routine 001 (Weekday Standard)
        {
            "timestamp": "2024-07-23T07:00:00Z",
            "location": "bedroom",
            "action": "wake_up",
            "duration": "5_minutes",
            "sensors": ["alarm_clock"],
            "sequence_id": "morning_routine_001"
        },
        {
            "timestamp": "2024-07-23T07:05:00Z",
            "location": "bathroom",
            "action": "brush_teeth",
            "duration": "4_minutes",
            "sensors": ["toothbrush", "sink"],
            "sequence_id": "morning_routine_001"
        },
        {
            "timestamp": "2024-07-23T07:10:00Z",
            "location": "kitchen",
            "action": "make_coffee",
            "duration": "6_minutes",
            "sensors": ["coffee_machine"],
            "sequence_id": "morning_routine_001"
        },
        {
            "timestamp": "2024-07-23T07:20:00Z",
            "location": "kitchen",
            "action": "eat_breakfast",
            "duration": "15_minutes",
            "sensors": ["plate", "utensils"],
            "sequence_id": "morning_routine_001"
        },
        {
            "timestamp": "2024-07-23T07:40:00Z",
            "location": "bedroom",
            "action": "get_dressed",
            "duration": "10_minutes",
            "sensors": ["wardrobe"],
            "sequence_id": "morning_routine_001"
        },
        
        # Morning Routine 002 (Weekend Relaxed)
        {
            "timestamp": "2024-07-27T09:00:00Z",
            "location": "bedroom",
            "action": "wake_up",
            "duration": "10_minutes",
            "sensors": ["natural_light"],
            "sequence_id": "morning_routine_002"
        },
        {
            "timestamp": "2024-07-27T09:15:00Z",
            "location": "kitchen",
            "action": "make_tea",
            "duration": "5_minutes",
            "sensors": ["kettle"],
            "sequence_id": "morning_routine_002"
        },
        {
            "timestamp": "2024-07-27T09:25:00Z",
            "location": "living_room",
            "action": "read_book",
            "duration": "30_minutes",
            "sensors": ["book"],
            "sequence_id": "morning_routine_002"
        },
        {
            "timestamp": "2024-07-27T10:00:00Z",
            "location": "bathroom",
            "action": "shower",
            "duration": "15_minutes",
            "sensors": ["shower"],
            "sequence_id": "morning_routine_002"
        },
        
        # Morning Routine 003 (Weekday Rushed)
        {
            "timestamp": "2024-07-24T07:30:00Z",
            "location": "bedroom",
            "action": "wake_up",
            "duration": "2_minutes",
            "sensors": ["alarm_clock"],
            "sequence_id": "morning_routine_003"
        },
        {
            "timestamp": "2024-07-24T07:32:00Z",
            "location": "bathroom",
            "action": "brush_teeth",
            "duration": "2_minutes",
            "sensors": ["toothbrush"],
            "sequence_id": "morning_routine_003"
        },
        {
            "timestamp": "2024-07-24T07:35:00Z",
            "location": "kitchen",
            "action": "brew_coffee",  # Synonym for make_coffee
            "duration": "3_minutes",
            "sensors": ["coffee_machine"],
            "sequence_id": "morning_routine_003"
        },
        {
            "timestamp": "2024-07-24T07:40:00Z",
            "location": "bedroom",
            "action": "get_dressed",
            "duration": "5_minutes",
            "sensors": ["wardrobe"],
            "sequence_id": "morning_routine_003"
        },
        {
            "timestamp": "2024-07-24T07:45:00Z",
            "location": "garage",
            "action": "commute",
            "duration": "25_minutes",
            "sensors": ["car"],
            "sequence_id": "morning_routine_003"
        }
    ]
    
    sample_data = [
        # Morning Routine 001 (Weekday Standard, Extended)
        {"timestamp": "2024-07-23T06:50:00Z", "location": "bedroom", "action": "wake_up", "duration": "5_minutes", "sensors": ["alarm_clock"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T06:55:00Z", "location": "bedroom", "action": "check_phone", "duration": "5_minutes", "sensors": ["smartphone"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:00:00Z", "location": "bathroom", "action": "brush_teeth", "duration": "4_minutes", "sensors": ["toothbrush", "sink"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:05:00Z", "location": "bathroom", "action": "wash_face", "duration": "3_minutes", "sensors": ["sink"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:08:00Z", "location": "bathroom", "action": "shower", "duration": "10_minutes", "sensors": ["shower"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:18:00Z", "location": "bathroom", "action": "apply_skincare", "duration": "3_minutes", "sensors": ["mirror"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:21:00Z", "location": "kitchen", "action": "make_coffee", "duration": "6_minutes", "sensors": ["coffee_machine"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:27:00Z", "location": "kitchen", "action": "prepare_breakfast", "duration": "10_minutes", "sensors": ["stove", "fridge"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:37:00Z", "location": "kitchen", "action": "eat_breakfast", "duration": "15_minutes", "sensors": ["plate", "utensils"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T07:52:00Z", "location": "bedroom", "action": "get_dressed", "duration": "10_minutes", "sensors": ["wardrobe"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T08:02:00Z", "location": "bedroom", "action": "pack_bag", "duration": "5_minutes", "sensors": ["backpack"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T08:07:00Z", "location": "living_room", "action": "check_calendar", "duration": "5_minutes", "sensors": ["laptop"], "sequence_id": "morning_routine_001"},
        {"timestamp": "2024-07-23T08:12:00Z", "location": "garage", "action": "leave_home", "duration": "2_minutes", "sensors": ["car_keys"], "sequence_id": "morning_routine_001"},

        # Morning Routine 002 (Weekend Relaxed, Extended)
        {"timestamp": "2024-07-27T09:00:00Z", "location": "bedroom", "action": "wake_up", "duration": "10_minutes", "sensors": ["natural_light"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T09:10:00Z", "location": "bedroom", "action": "stretch", "duration": "5_minutes", "sensors": ["yoga_mat"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T09:15:00Z", "location": "balcony", "action": "drink_water", "duration": "3_minutes", "sensors": ["glass"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T09:18:00Z", "location": "kitchen", "action": "make_tea", "duration": "5_minutes", "sensors": ["kettle"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T09:23:00Z", "location": "living_room", "action": "listen_to_music", "duration": "10_minutes", "sensors": ["speaker"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T09:33:00Z", "location": "living_room", "action": "journal_writing", "duration": "10_minutes", "sensors": ["notebook"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T09:43:00Z", "location": "living_room", "action": "read_book", "duration": "30_minutes", "sensors": ["book"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T10:13:00Z", "location": "bathroom", "action": "shower", "duration": "15_minutes", "sensors": ["shower"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T10:28:00Z", "location": "bathroom", "action": "apply_skincare", "duration": "5_minutes", "sensors": ["mirror"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T10:33:00Z", "location": "kitchen", "action": "prepare_brunch", "duration": "20_minutes", "sensors": ["stove", "fridge"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T10:53:00Z", "location": "kitchen", "action": "eat_brunch", "duration": "25_minutes", "sensors": ["plate", "utensils"], "sequence_id": "morning_routine_002"},
        {"timestamp": "2024-07-27T11:18:00Z", "location": "balcony", "action": "enjoy_coffee", "duration": "15_minutes", "sensors": ["coffee_mug"], "sequence_id": "morning_routine_002"},

        # Morning Routine 003 (Weekday Rushed, Extended)
        {"timestamp": "2024-07-24T07:30:00Z", "location": "bedroom", "action": "wake_up", "duration": "2_minutes", "sensors": ["alarm_clock"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:32:00Z", "location": "bedroom", "action": "check_phone", "duration": "3_minutes", "sensors": ["smartphone"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:35:00Z", "location": "bathroom", "action": "brush_teeth", "duration": "2_minutes", "sensors": ["toothbrush"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:37:00Z", "location": "bathroom", "action": "quick_shower", "duration": "5_minutes", "sensors": ["shower"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:42:00Z", "location": "bathroom", "action": "get_ready", "duration": "3_minutes", "sensors": ["mirror"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:45:00Z", "location": "kitchen", "action": "brew_coffee", "duration": "3_minutes", "sensors": ["coffee_machine"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:48:00Z", "location": "kitchen", "action": "toast_bread", "duration": "2_minutes", "sensors": ["toaster"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:50:00Z", "location": "bedroom", "action": "get_dressed", "duration": "5_minutes", "sensors": ["wardrobe"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:55:00Z", "location": "kitchen", "action": "grab_snack", "duration": "2_minutes", "sensors": ["fridge"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:57:00Z", "location": "living_room", "action": "grab_keys_wallet", "duration": "2_minutes", "sensors": ["table"], "sequence_id": "morning_routine_003"},
        {"timestamp": "2024-07-24T07:59:00Z", "location": "garage", "action": "commute", "duration": "25_minutes", "sensors": ["car"], "sequence_id": "morning_routine_003"},
        
        # Morning Routine 004 (Weekday Fitness Focused)
        {"timestamp": "2024-07-25T05:45:00Z", "location": "bedroom", "action": "wake_up", "duration": "5_minutes", "sensors": ["alarm_clock"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T05:50:00Z", "location": "kitchen", "action": "drink_water", "duration": "3_minutes", "sensors": ["glass"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T05:53:00Z", "location": "bedroom", "action": "change_into_gym_clothes", "duration": "4_minutes", "sensors": ["wardrobe"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T05:57:00Z", "location": "living_room", "action": "warm_up_exercises", "duration": "8_minutes", "sensors": ["yoga_mat"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T06:05:00Z", "location": "outdoors", "action": "morning_run", "duration": "25_minutes", "sensors": ["fitness_tracker"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T06:30:00Z", "location": "living_room", "action": "stretch", "duration": "10_minutes", "sensors": ["yoga_mat"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T06:40:00Z", "location": "kitchen", "action": "prepare_protein_shake", "duration": "5_minutes", "sensors": ["blender"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T06:45:00Z", "location": "bathroom", "action": "shower", "duration": "10_minutes", "sensors": ["shower"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T06:55:00Z", "location": "bathroom", "action": "brush_teeth", "duration": "3_minutes", "sensors": ["toothbrush"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T06:58:00Z", "location": "bathroom", "action": "apply_skincare", "duration": "4_minutes", "sensors": ["mirror"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T07:02:00Z", "location": "bedroom", "action": "get_dressed_for_work", "duration": "8_minutes", "sensors": ["wardrobe"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T07:10:00Z", "location": "kitchen", "action": "make_light_breakfast", "duration": "12_minutes", "sensors": ["stove", "fridge"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T07:22:00Z", "location": "kitchen", "action": "eat_breakfast", "duration": "15_minutes", "sensors": ["plate", "utensils"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T07:37:00Z", "location": "living_room", "action": "review_emails", "duration": "10_minutes", "sensors": ["laptop"], "sequence_id": "morning_routine_004"},
        {"timestamp": "2024-07-25T07:47:00Z", "location": "garage", "action": "leave_home", "duration": "3_minutes", "sensors": ["car_keys"], "sequence_id": "morning_routine_004"},
        
        # Morning Routine 005 (Weekend Mindfulness)
        {"timestamp": "2024-07-28T07:30:00Z", "location": "bedroom", "action": "wake_up", "duration": "10_minutes", "sensors": ["natural_light"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T07:40:00Z", "location": "bedroom", "action": "stretch", "duration": "5_minutes", "sensors": ["yoga_mat"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T07:45:00Z", "location": "kitchen", "action": "brew_coffee", "duration": "5_minutes", "sensors": ["coffee_machine"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T07:50:00Z", "location": "living_room", "action": "light_breakfast", "duration": "15_minutes", "sensors": ["plate"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T08:05:00Z", "location": "balcony", "action": "morning_reflection", "duration": "10_minutes", "sensors": ["notebook"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T08:15:00Z", "location": "living_room", "action": "read_articles", "duration": "20_minutes", "sensors": ["tablet"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T08:35:00Z", "location": "bathroom", "action": "shower", "duration": "12_minutes", "sensors": ["shower"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T08:47:00Z", "location": "bathroom", "action": "brush_teeth", "duration": "3_minutes", "sensors": ["toothbrush"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T08:50:00Z", "location": "bathroom", "action": "skincare_routine", "duration": "5_minutes", "sensors": ["mirror"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T08:55:00Z", "location": "bedroom", "action": "dress_comfortably", "duration": "6_minutes", "sensors": ["wardrobe"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T09:01:00Z", "location": "living_room", "action": "set_up_workspace", "duration": "8_minutes", "sensors": ["laptop"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T09:09:00Z", "location": "living_room", "action": "plan_day", "duration": "10_minutes", "sensors": ["planner"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T09:19:00Z", "location": "kitchen", "action": "prepare_snack", "duration": "7_minutes", "sensors": ["fridge"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T09:26:00Z", "location": "living_room", "action": "start_creative_work", "duration": "30_minutes", "sensors": ["laptop"], "sequence_id": "morning_routine_005"},
        {"timestamp": "2024-07-28T09:56:00Z", "location": "living_room", "action": "take_short_break", "duration": "10_minutes", "sensors": ["sofa"], "sequence_id": "morning_routine_005"},
        # Afternoon Routine 001 (Weekday Standard, Extended)
          {
            "timestamp": "2024-07-23T13:30:00Z",
            "location": "office_desk",
            "action": "resume_work",
            "duration": "90_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T15:00:00Z",
            "location": "office_breakroom",
            "action": "drink_coffee",
            "duration": "10_minutes",
            "sensors": ["coffee_machine"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T15:10:00Z",
            "location": "office_breakroom",
            "action": "chat_with_colleague",
            "duration": "5_minutes",
            "sensors": ["voice"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T15:15:00Z",
            "location": "meeting_room",
            "action": "attend_meeting",
            "duration": "45_minutes",
            "sensors": ["laptop", "projector"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T16:00:00Z",
            "location": "hallway",
            "action": "short_walk",
            "duration": "5_minutes",
            "sensors": ["fitness_tracker"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T16:10:00Z",
            "location": "office_desk",
            "action": "wrap_up_tasks",
            "duration": "50_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T17:00:00Z",
            "location": "office_desk",
            "action": "respond_to_emails",
            "duration": "20_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T17:20:00Z",
            "location": "office_desk",
            "action": "organize_files",
            "duration": "15_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T17:40:00Z",
            "location": "office_desk",
            "action": "plan_tomorrow",
            "duration": "10_minutes",
            "sensors": ["planner", "computer"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T17:50:00Z",
            "location": "office_desk",
            "action": "log_off_systems",
            "duration": "5_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T17:55:00Z",
            "location": "office_desk",
            "action": "clean_workspace",
            "duration": "5_minutes",
            "sensors": ["desk"],
            "sequence_id": "afternoon_routine_001"
        },
        {
            "timestamp": "2024-07-23T18:00:00Z",
            "location": "elevator",
            "action": "leave_office",
            "duration": "5_minutes",
            "sensors": ["motion"],
            "sequence_id": "afternoon_routine_001"
        },

        # Afternoon Routine 002 (Weekend Relaxed, Extended)
        {
            "timestamp": "2024-07-27T14:00:00Z",
            "location": "living_room",
            "action": "watch_tv",
            "duration": "40_minutes",
            "sensors": ["tv"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T14:40:00Z",
            "location": "living_room",
            "action": "scroll_social_media",
            "duration": "10_minutes",
            "sensors": ["phone"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T14:50:00Z",
            "location": "outdoors",
            "action": "go_for_walk",
            "duration": "30_minutes",
            "sensors": ["fitness_tracker"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T15:20:00Z",
            "location": "park",
            "action": "sit_on_bench",
            "duration": "10_minutes",
            "sensors": ["fitness_tracker"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T15:30:00Z",
            "location": "supermarket",
            "action": "grocery_shopping",
            "duration": "50_minutes",
            "sensors": ["shopping_cart"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T16:20:00Z",
            "location": "parking_lot",
            "action": "load_groceries",
            "duration": "10_minutes",
            "sensors": ["car_trunk"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T16:30:00Z",
            "location": "kitchen",
            "action": "prepare_snack",
            "duration": "20_minutes",
            "sensors": ["fridge", "utensils"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T16:50:00Z",
            "location": "dining_table",
            "action": "eat_snack",
            "duration": "15_minutes",
            "sensors": ["plate", "glass"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T17:05:00Z",
            "location": "living_room",
            "action": "listen_to_music",
            "duration": "20_minutes",
            "sensors": ["speaker"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T17:25:00Z",
            "location": "living_room",
            "action": "read_book",
            "duration": "30_minutes",
            "sensors": ["lamp"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T17:55:00Z",
            "location": "balcony",
            "action": "drink_tea",
            "duration": "15_minutes",
            "sensors": ["cup"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T18:10:00Z",
            "location": "living_room",
            "action": "browse_internet",
            "duration": "20_minutes",
            "sensors": ["tablet"],
            "sequence_id": "afternoon_routine_002"
        },
        {
            "timestamp": "2024-07-27T18:30:00Z",
            "location": "bedroom",
            "action": "afternoon_nap",
            "duration": "30_minutes",
            "sensors": ["bed"],
            "sequence_id": "afternoon_routine_002"
        },

        # Afternoon Routine 003 (Weekday Rushed, Extended)
        {
            "timestamp": "2024-07-24T13:10:00Z",
            "location": "office_desk",
            "action": "check_emails",
            "duration": "15_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_003"
        },
        {
            "timestamp": "2024-07-24T13:30:00Z",
            "location": "office_desk",
            "action": "resume_work",
            "duration": "70_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_003"
        },
        {
            "timestamp": "2024-07-24T14:45:00Z",
            "location": "office_breakroom",
            "action": "grab_snack",
            "duration": "10_minutes",
            "sensors": ["snack_pack"],
            "sequence_id": "afternoon_routine_003"
        },
        {
            "timestamp": "2024-07-24T15:00:00Z",
            "location": "meeting_room",
            "action": "team_discussion",
            "duration": "30_minutes",
            "sensors": ["laptop", "notebook"],
            "sequence_id": "afternoon_routine_003"
        },
        {
            "timestamp": "2024-07-24T15:40:00Z",
            "location": "office_desk",
            "action": "wrap_up_tasks",
            "duration": "40_minutes",
            "sensors": ["computer"],
            "sequence_id": "afternoon_routine_003"
        },
        # Night Routine 001 (Weekday Standard, Extended)
        {
            "timestamp": "2024-07-23T19:00:00Z",
            "location": "kitchen",
            "action": "prepare_dinner",
            "duration": "30_minutes",
            "sensors": ["stove", "fridge"],
            "sequence_id": "night_routine_001"
        },
        {
            "timestamp": "2024-07-23T19:30:00Z",
            "location": "dining_room",
            "action": "eat_dinner",
            "duration": "30_minutes",
            "sensors": ["plate", "utensils"],
            "sequence_id": "night_routine_001"
        },
        {
            "timestamp": "2024-07-23T20:15:00Z",
            "location": "living_room",
            "action": "watch_tv",
            "duration": "45_minutes",
            "sensors": ["tv"],
            "sequence_id": "night_routine_001"
        },
        {
            "timestamp": "2024-07-23T21:10:00Z",
            "location": "bathroom",
            "action": "shower",
            "duration": "15_minutes",
            "sensors": ["shower"],
            "sequence_id": "night_routine_001"
        },
        {
            "timestamp": "2024-07-23T21:30:00Z",
            "location": "bedroom",
            "action": "read_book",
            "duration": "20_minutes",
            "sensors": ["lamp", "book"],
            "sequence_id": "night_routine_001"
        },
        {
            "timestamp": "2024-07-23T22:00:00Z",
            "location": "bedroom",
            "action": "go_to_bed",
            "duration": "8_hours",
            "sensors": ["bed"],
            "sequence_id": "night_routine_001"
        },

        # Night Routine 002 (Weekend Relaxed, Extended)
        {
            "timestamp": "2024-07-27T20:00:00Z",
            "location": "living_room",
            "action": "video_call_friends",
            "duration": "40_minutes",
            "sensors": ["smartphone"],
            "sequence_id": "night_routine_002"
        },
        {
            "timestamp": "2024-07-27T20:45:00Z",
            "location": "kitchen",
            "action": "prepare_snack",
            "duration": "15_minutes",
            "sensors": ["microwave", "fridge"],
            "sequence_id": "night_routine_002"
        },
        {
            "timestamp": "2024-07-27T21:10:00Z",
            "location": "living_room",
            "action": "play_video_games",
            "duration": "50_minutes",
            "sensors": ["game_console"],
            "sequence_id": "night_routine_002"
        },
        {
            "timestamp": "2024-07-27T22:10:00Z",
            "location": "bathroom",
            "action": "brush_teeth",
            "duration": "5_minutes",
            "sensors": ["toothbrush", "sink"],
            "sequence_id": "night_routine_002"
        },
        {
            "timestamp": "2024-07-27T22:20:00Z",
            "location": "bedroom",
            "action": "read_book",
            "duration": "25_minutes",
            "sensors": ["lamp", "book"],
            "sequence_id": "night_routine_002"
        },
        {
            "timestamp": "2024-07-27T22:50:00Z",
            "location": "bedroom",
            "action": "go_to_bed",
            "duration": "9_hours",
            "sensors": ["bed"],
            "sequence_id": "night_routine_002"
        },

        # Night Routine 003 (Weekday Rushed, Extended)
        {
            "timestamp": "2024-07-24T20:00:00Z",
            "location": "kitchen",
            "action": "reheat_leftovers",
            "duration": "15_minutes",
            "sensors": ["microwave", "fridge"],
            "sequence_id": "night_routine_003"
        },
        {
            "timestamp": "2024-07-24T20:20:00Z",
            "location": "living_room",
            "action": "eat_dinner",
            "duration": "20_minutes",
            "sensors": ["plate", "utensils"],
            "sequence_id": "night_routine_003"
        },
        {
            "timestamp": "2024-07-24T20:50:00Z",
            "location": "bedroom",
            "action": "check_phone",
            "duration": "15_minutes",
            "sensors": ["smartphone"],
            "sequence_id": "night_routine_003"
        },
        {
            "timestamp": "2024-07-24T21:10:00Z",
            "location": "bathroom",
            "action": "quick_shower",
            "duration": "10_minutes",
            "sensors": ["shower"],
            "sequence_id": "night_routine_003"
        },
        {
            "timestamp": "2024-07-24T21:25:00Z",
            "location": "bedroom",
            "action": "scroll_social_media",
            "duration": "20_minutes",
            "sensors": ["smartphone"],
            "sequence_id": "night_routine_003"
        },
        {
            "timestamp": "2024-07-24T21:50:00Z",
            "location": "bedroom",
            "action": "go_to_bed",
            "duration": "7_hours",
            "sensors": ["bed"],
            "sequence_id": "night_routine_003"
        }
    ]


    # file_path = Path("../datasetEvaluateGraph/action_label/action_labels_hh102.json")
    # with open(file_path, "r") as f:
    #     sample_data = json.load(f)


    folder_path = Path("../datasetEvaluateGraph/action_label")
    sample_data = []
    for json_file in folder_path.glob("*.json"):
        with open(json_file, "r") as f:
            data = json.load(f)
            sample_data.extend(data)  # assumes each file contains a list

    # Build the graph a
    builder = GraphRAGBuilder()
    graph = builder.build_graph(sample_data)

    
    # Print some statistics
    print("\n📊 Graph Statistics:")
    print(f"Activities: {len(graph['activity_nodes'])}")
    print(f"Routines: {len(graph['routine_nodes'])}")
    print(f"Edges: {len(graph['edges'])}")
    
    print("\n🎯 Sample Activity Nodes:")
    for name, node in list(graph['activity_nodes'].items())[:3]:
        print(f"  {name}: synonyms={node['synonyms']}, freq={node['frequency']}")
    
    print("\n🔗 Sample Edges:")
    for edge_name, edge in list(graph['edges'].items())[:3]:
        print(f"  {edge_name}: global_weight={edge['weight_global']:.3f}")
        
    # Save graph to file
    with open('knowledge_graph.json', 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_graph = json.loads(json.dumps(graph, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x))
        json.dump(serializable_graph, f, indent=2)
    
    visualize_knowledge_graph(graph)
    
    print("\n💾 Graph saved to 'knowledge_graph.json'")
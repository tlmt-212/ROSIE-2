import json
import random
import uuid
from pathlib import Path
from collections import defaultdict


def extract_routine_context(seq_id):
    """Extract routine context from sequence_id"""
    try:
        parts = seq_id.split('-')
        if len(parts) >= 5:
            session = parts[1].capitalize()
            day_of_week = parts[-1]
            weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
            day_type = 'Weekday' if day_of_week in weekdays else 'Weekend'
            return f"{session} {day_type}"
    except:
        pass
    return "Unknown"


def generate_test_queries(data_dir, output_file='test_queries.json', num_queries=50):
    """
    Generate test queries from existing action logs.
    These will be used to test the model on truly unseen nodes.
    """
    data_dir = Path(data_dir)
    
    # Load all logs
    all_logs = []
    for json_file in data_dir.glob("*.json"):
        with open(json_file, 'r') as f:
            try:
                data = json.load(f)
                if isinstance(data, list):
                    all_logs.extend(data)
                else:
                    all_logs.append(data)
            except json.JSONDecodeError:
                print(f"Error reading {json_file}")
    
    # Sort by sequence and timestamp
    all_logs.sort(key=lambda x: (x['sequence_id'], x['timestamp']))
    
    # Group by sequence
    sequences = defaultdict(list)
    for log in all_logs:
        sequences[log['sequence_id']].append(log)
    
    print(f"Loaded {len(all_logs)} logs from {len(sequences)} sequences")
    
    # Generate queries
    queries = []
    sequence_list = list(sequences.items())
    random.shuffle(sequence_list)
    
    for seq_id, seq_logs in sequence_list[:num_queries]:
        if len(seq_logs) < 2:
            continue
        
        # Pick a random position in the sequence (not the last one)
        position = random.randint(0, len(seq_logs) - 2)
        current_log = seq_logs[position]
        
        # Get next 1-3 actions as ground truth
        ground_truth = []
        for i in range(1, min(4, len(seq_logs) - position)):
            ground_truth.append(seq_logs[position + i]['action'])
        
        # Extract routine context
        routine_context = extract_routine_context(seq_id)
        
        # Create query
        query = {
            "query_id": str(uuid.uuid4()),
            "start_action": current_log['action'],
            "routine_context": routine_context,
            "query_text": f"I'm doing {current_log['action']} at {current_log['location']} during {routine_context.lower()}.",
            "ground_truth": ground_truth,
            "source_sequence": seq_id,
            "source_file": current_log.get('source_file', 'unknown'),
            "frequency": 1,
            "start_timestamp": current_log['timestamp'],
            "location": current_log['location'],
            "sensors": current_log.get('sensors', [])
        }
        
        queries.append(query)
        
        if len(queries) >= num_queries:
            break
    
    # Save queries
    with open(output_file, 'w') as f:
        json.dump(queries, f, indent=2)
    
    print(f"\nGenerated {len(queries)} test queries")
    
    # Show statistics
    routine_counts = defaultdict(int)
    action_counts = defaultdict(int)
    
    for query in queries:
        routine_counts[query['routine_context']] += 1
        action_counts[query['start_action']] += 1
    
    print("\n=== Query Statistics ===")
    print("\nRoutine Context Distribution:")
    for routine, count in sorted(routine_counts.items()):
        print(f"  {routine:20s}: {count:3d} queries")
    
    print("\nTop 10 Start Actions:")
    for action, count in sorted(action_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {action:20s}: {count:3d} queries")
    
    print(f"\nTest queries saved to {output_file}")
    return queries


if __name__ == '__main__':
    random.seed(42)
    generate_test_queries("../datasetEvaluateGraph/action_label/", "test_queries.json", 50)
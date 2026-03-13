import os
import json
import pickle
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

class ContextBuilder:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        """Initialize with the all-MiniLM model (lightweight and fast)."""
        self.model = SentenceTransformer(model_name)
        self.chunks = []
        self.embeddings = None
        self.index = None
        
    def _get_chunk_name(self, sequence_id):
        parts = sequence_id.split('-')
        time_period = parts[1]
        day = parts[4]
        
        is_weekend = day in ['Saturday', 'Sunday']
        period = 'Weekend' if is_weekend else 'Weekday'
        
        return f"{time_period.capitalize()} {period}"
    
    def load_json_files_from_dir(self, dir_path):
        """Load all JSON files from a directory"""
        json_files = [os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.json')]
        print(f"Found {len(json_files)} JSON files in {dir_path}")

        for file_path in json_files:
            with open(file_path, 'r') as f:
                data = json.load(f)
                for item in data:
                    chunk = {
                        'sequence_id': item['sequence_id'],
                        'content': item['paragraph_summary'],
                        'chunk_name': self._get_chunk_name(item['sequence_id'])
                    }
                    self.chunks.append(chunk)
        print(f"Loaded {len(self.chunks)} chunks total.")
    
    def build_index(self):
        texts = [chunk['content'] for chunk in self.chunks]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)
        
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings.astype('float32'))
    
    def save(self, save_dir='rag_data'):
        Path(save_dir).mkdir(exist_ok=True)
        
        faiss.write_index(self.index, f'{save_dir}/faiss.index')
        
        with open(f'{save_dir}/chunks.pkl', 'wb') as f:
            pickle.dump(self.chunks, f)
        
        with open(f'{save_dir}/embeddings.npy', 'wb') as f:
            np.save(f, self.embeddings)

if __name__ == '__main__':
    builder = ContextBuilder()
    builder.load_json_files_from_dir('../datasetEvaluateGraph/summary')
    builder.build_index()
    builder.save()
"""
FAISS Flat Indexer for OpenAI Small 1024D Embeddings
Handles FAISS flat index creation, saving, loading, and searching.
Optimized for exact similarity search with high accuracy.
"""

import faiss
import numpy as np
import pickle
from typing import List, Tuple, Dict, Any
import os

class FAISSIndexer:
    """Handles FAISS flat index operations for OpenAI small 1024D embeddings."""
    
    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = None
        
        print(f"✅ FAISS Flat Indexer initialized for {embedding_dim}D embeddings (OpenAI Small 1024D)")
    
    def build_flat_index(self, embeddings: np.ndarray, metadata: List[Dict]) -> None:
        """
        Build FAISS flat index from embeddings for exact similarity search.
        
        Args:
            embeddings: Array of embeddings
            metadata: List of metadata for each embedding
        """
        print(f"🔨 Building FLAT index with {len(embeddings)} vectors...")
        print(f"🎯 Using exact similarity search for maximum accuracy")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Flat index - exact search, good for small to medium datasets
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product for normalized embeddings
        
        # Add embeddings to index
        self.index.add(embeddings)
        self.metadata = metadata
        
        print(f"✅ FLAT index built successfully with {self.index.ntotal} vectors")
        print(f"🔍 Search type: Exact similarity search")
        print(f"📈 Accuracy: 100% (exact results)")
    
    def save_index(self, index_path: str, metadata_path: str) -> None:
        """Save the index and metadata to files."""
        if self.index is None:
            raise ValueError("No index to save. Build an index first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        print(f"✅ Index saved to {index_path}")
        print(f"✅ Metadata saved to {metadata_path}")
    
    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load the index and metadata from files."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        print(f"✅ Index loaded from {index_path}")
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        print(f"✅ Metadata loaded from {metadata_path}")
        print(f"📊 Index contains {self.index.ntotal} vectors")
        
        return self.metadata
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar embeddings using exact similarity search.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            Tuple of (scores, indices)
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        # Ensure query is the right shape and type
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype(np.float32)
        
        # Search the flat index using exact similarity
        scores, indices = self.index.search(query_embedding, k)
        
        return scores[0], indices[0]
    
    def get_index_info(self) -> Dict[str, Any]:
        """Get information about the current flat index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        info = {
            "index_type": "IndexFlatIP",
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "is_trained": True,  # Flat index doesn't need training
            "metric_type": "Inner Product",
            "search_type": "Exact similarity search",
            "accuracy": "100% (exact results)"
        }
        
        return info

"""
FAISS HNSW Index Builder for OpenAI Embeddings
Creates and manages FAISS HNSW indexes with OpenAI embeddings.
Optimized for fast approximate similarity search with high accuracy.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple

class FAISSIndexer:
    """Handles FAISS HNSW index creation and management for OpenAI embeddings."""
    
    def __init__(self, embedding_dim: int = 3072):
        self.embedding_dim = embedding_dim
        self.index = None
        print(f"✅ FAISS HNSW Indexer initialized for {embedding_dim}D embeddings (OpenAI Large)")
    
    def create_hnsw_index(self) -> faiss.Index:
        """Create a FAISS HNSW index for fast approximate similarity search."""
        print(f"🔄 Creating FAISS HNSW index for {self.embedding_dim}D embeddings...")
        print(f"🎯 Using graph-based approximate search for speed and accuracy")
        
        # HNSW index for fast approximate search
        M = 32  # Number of connections per node (higher = better quality, more memory)
        self.index = faiss.IndexHNSWFlat(self.embedding_dim, M, faiss.METRIC_INNER_PRODUCT)
        
        # Set construction parameters for better quality
        self.index.hnsw.efConstruction = 200  # Higher = better quality, slower build
        self.index.hnsw.efSearch = 64  # Higher = better quality, slower search
        
        print(f"✅ Created FAISS HNSW index with {self.embedding_dim} dimensions")
        print(f"🔍 Search type: Graph-based approximate search")
        print(f"📈 Accuracy: High (tunable with efSearch parameter)")
        print(f"⚡ Speed: Fast approximate search")
        print(f"🔧 Parameters: M={M}, efConstruction=200, efSearch=64")
        
        return self.index
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict] = None):
        """Add embeddings to the HNSW index."""
        if self.index is None:
            raise ValueError("Index not created. Call create_hnsw_index() first.")
        
        # Normalize embeddings for Inner Product similarity
        embeddings_normalized = self._normalize_embeddings(embeddings)
        
        # Add embeddings to HNSW index (no training needed)
        self.index.add(embeddings_normalized)
        
        print(f"✅ Added {len(embeddings)} embeddings to HNSW index")
        print(f"📊 Total vectors in index: {self.index.ntotal}")
        print(f"🔍 Ready for fast approximate similarity search")
        
        return self.index
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar embeddings using HNSW approximate search."""
        if self.index is None:
            raise ValueError("Index not created. Call create_hnsw_index() first.")
        
        # Normalize query embedding
        query_normalized = self._normalize_embeddings(query_embedding.reshape(1, -1))
        
        # Search using HNSW approximate search
        scores, indices = self.index.search(query_normalized, k)
        
        return scores[0], indices[0]
    
    def save_index(self, index_path: str, metadata_path: str, metadata: List[Dict]):
        """Save the index and metadata to disk."""
        if not os.path.exists('models'):
            os.makedirs('models')
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"✅ Index saved to {index_path}")
        print(f"✅ Metadata saved to {metadata_path}")
    
    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load the index and metadata from disk."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        print(f"✅ Index loaded from {index_path}")
        print(f"✅ Metadata loaded from {metadata_path}")
        print(f"📊 Index contains {self.index.ntotal} vectors")
        
        return metadata
    
    def set_ef_search(self, ef_search: int):
        """Set the efSearch parameter for HNSW search quality."""
        if self.index is None:
            raise ValueError("Index not created. Call create_hnsw_index() first.")
        
        self.index.hnsw.efSearch = ef_search
        print(f"✅ Set efSearch to {ef_search}")
    
    def get_hnsw_stats(self) -> Dict:
        """Get HNSW index statistics."""
        if self.index is None:
            raise ValueError("Index not created. Call create_hnsw_index() first.")
        
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "M": self.index.hnsw.M,
            "efConstruction": self.index.hnsw.efConstruction,
            "efSearch": self.index.hnsw.efSearch,
            "max_level": self.index.hnsw.max_level,
            "entry_point": self.index.hnsw.entry_point
        }
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms

"""
FAISS Flat Index Builder for OpenAI Embeddings
Creates and manages FAISS flat indexes with OpenAI embeddings.
Optimized for exact similarity search with high accuracy.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple

class FAISSIndexer:
    """Handles FAISS flat index creation and management for OpenAI embeddings."""
    
    def __init__(self, embedding_dim: int = 3072):
        self.embedding_dim = embedding_dim
        self.index = None
        print(f"✅ FAISS Flat Indexer initialized for {embedding_dim}D embeddings (OpenAI Large)")
    
    def create_flat_index(self) -> faiss.Index:
        """Create a FAISS flat index for exact similarity search."""
        print(f"🔄 Creating FAISS flat index for {self.embedding_dim}D embeddings...")
        print(f"🎯 Using exact similarity search for maximum accuracy")
        
        # Flat index for exact search (best for small to medium datasets)
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product for normalized embeddings
        
        print(f"✅ Created FAISS flat index with {self.embedding_dim} dimensions")
        print(f"🔍 Search type: Exact similarity search")
        print(f"📈 Accuracy: 100% (exact results)")
        
        return self.index
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict] = None):
        """Add embeddings to the flat index."""
        if self.index is None:
            raise ValueError("Index not created. Call create_flat_index() first.")
        
        # Normalize embeddings for Inner Product similarity
        embeddings_normalized = self._normalize_embeddings(embeddings)
        
        # Add embeddings to flat index (no training needed)
        self.index.add(embeddings_normalized)
        
        print(f"✅ Added {len(embeddings)} embeddings to flat index")
        print(f"📊 Total vectors in index: {self.index.ntotal}")
        print(f"🔍 Ready for exact similarity search")
        
        return self.index
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar embeddings using exact similarity search."""
        if self.index is None:
            raise ValueError("Index not created. Call create_flat_index() first.")
        
        # Normalize query embedding
        query_normalized = self._normalize_embeddings(query_embedding.reshape(1, -1))
        
        # Search using exact similarity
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
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms

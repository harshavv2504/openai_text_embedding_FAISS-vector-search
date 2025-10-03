"""
FAISS IVF Index Builder for OpenAI Embeddings
Creates and manages FAISS IVF indexes with OpenAI embeddings.
Optimized for efficient approximate similarity search with clustering-based indexing.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple

class FAISSIndexer:
    """Handles FAISS IVF index creation and management for OpenAI embeddings."""
    
    def __init__(self, embedding_dim: int = 3072):
        self.embedding_dim = embedding_dim
        self.index = None
        print(f"✅ FAISS IVF Indexer initialized for {embedding_dim}D embeddings (OpenAI Large)")
    
    def create_ivf_index(self) -> faiss.Index:
        """Create a FAISS IVF index for efficient approximate similarity search."""
        print(f"🔄 Creating FAISS IVF index for {self.embedding_dim}D embeddings...")
        print(f"🎯 Using clustering-based approximate search for efficiency")
        
        # Calculate optimal nlist based on dataset size
        # For now, we'll use a reasonable default that can be adjusted
        nlist = 128  # Number of clusters (can be tuned based on dataset size)
        
        # Create quantizer (flat index for cluster centroids)
        quantizer = faiss.IndexFlatIP(self.embedding_dim)
        
        # Create IVF index
        self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist, faiss.METRIC_INNER_PRODUCT)
        
        # Set nprobe (number of clusters to search)
        nprobe = min(16, nlist)  # Search in 16 clusters by default
        self.index.nprobe = nprobe
        
        print(f"✅ Created FAISS IVF index with {self.embedding_dim} dimensions")
        print(f"🔍 Search type: Clustering-based approximate search")
        print(f"📈 Accuracy: Good (tunable with nprobe parameter)")
        print(f"⚡ Efficiency: Optimized for large datasets")
        print(f"🔧 Parameters: nlist={nlist}, nprobe={nprobe}")
        
        return self.index
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict] = None):
        """Add embeddings to the IVF index."""
        if self.index is None:
            raise ValueError("Index not created. Call create_ivf_index() first.")
        
        # Normalize embeddings for Inner Product similarity
        embeddings_normalized = self._normalize_embeddings(embeddings)
        
        # Train IVF index (required before adding vectors)
        if not self.index.is_trained:
            print("🔄 Training IVF index with embeddings...")
            self.index.train(embeddings_normalized)
            print("✅ IVF index training completed")
        
        # Add embeddings to IVF index
        self.index.add(embeddings_normalized)
        
        print(f"✅ Added {len(embeddings)} embeddings to IVF index")
        print(f"📊 Total vectors in index: {self.index.ntotal}")
        print(f"🔍 Ready for clustering-based approximate search")
        
        return self.index
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar embeddings using IVF approximate search."""
        if self.index is None:
            raise ValueError("Index not created. Call create_ivf_index() first.")
        
        # Normalize query embedding
        query_normalized = self._normalize_embeddings(query_embedding.reshape(1, -1))
        
        # Search using IVF approximate search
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
    
    def set_nprobe(self, nprobe: int):
        """Set the nprobe parameter for IVF search quality."""
        if self.index is None:
            raise ValueError("Index not created. Call create_ivf_index() first.")
        
        self.index.nprobe = nprobe
        print(f"✅ Set nprobe to {nprobe}")
    
    def get_ivf_stats(self) -> Dict:
        """Get IVF index statistics."""
        if self.index is None:
            raise ValueError("Index not created. Call create_ivf_index() first.")
        
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "nlist": self.index.nlist,
            "nprobe": self.index.nprobe,
            "is_trained": self.index.is_trained,
            "quantizer_type": type(self.index.quantizer).__name__
        }
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms

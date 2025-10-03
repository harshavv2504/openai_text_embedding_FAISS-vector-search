"""
FAISS IVF Indexer for OpenAI Small Embeddings
Specialized FAISS indexer optimized for IVF (Inverted File) index with OpenAI text-embedding-3-small.
Provides efficient approximate search for large-scale document retrieval.
"""

import faiss
import numpy as np
import pickle
from typing import List, Tuple, Dict, Any
import os

class FAISSIVFIndexer:
    """Specialized FAISS IVF indexer for OpenAI small embeddings with optimized clustering."""
    
    def __init__(self, embedding_dim: int, nlist: int = None):
        """
        Initialize the IVF indexer.
        
        Args:
            embedding_dim: Dimension of embeddings
            nlist: Number of clusters (auto-calculated if None)
        """
        self.embedding_dim = embedding_dim
        self.nlist = nlist
        self.index = None
        self.metadata = None
        
        print(f"✅ FAISS IVF Indexer initialized for {embedding_dim}D embeddings")
        print(f"🎯 IVF clustering will be optimized for your dataset size")
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict]) -> None:
        """
        Build optimized IVF index from embeddings.
        
        Args:
            embeddings: Array of embeddings
            metadata: List of metadata for each embedding
        """
        print(f"🔨 Building IVF index with {len(embeddings)} vectors...")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Calculate optimal number of clusters for IVF
        if self.nlist is None:
            # Adaptive clustering based on dataset size
            if len(embeddings) < 1000:
                self.nlist = min(50, max(10, len(embeddings) // 20))
            elif len(embeddings) < 10000:
                self.nlist = min(100, max(50, len(embeddings) // 50))
            else:
                self.nlist = min(200, max(100, len(embeddings) // 100))
        
        print(f"🎯 Using {self.nlist} clusters for IVF index")
        
        # Create IVF index with optimized parameters
        quantizer = faiss.IndexFlatIP(self.embedding_dim)
        self.index = faiss.IndexIVFFlat(
            quantizer, 
            self.embedding_dim, 
            self.nlist, 
            faiss.METRIC_INNER_PRODUCT
        )
        
        # Set IVF search parameters for optimal performance
        self.index.nprobe = min(10, max(1, self.nlist // 10))  # Search in top clusters
        
        # Train the index
        print(f"🎯 Training IVF index with {self.nlist} clusters...")
        self.index.train(embeddings)
        
        # Add embeddings to index
        self.index.add(embeddings)
        self.metadata = metadata
        
        print(f"✅ IVF index built successfully with {self.index.ntotal} vectors")
        print(f"🔍 Search will probe {self.index.nprobe} clusters for optimal speed/accuracy balance")
    
    def save_index(self, index_path: str, metadata_path: str) -> None:
        """Save the IVF index and metadata to files."""
        if self.index is None:
            raise ValueError("No index to save. Build an index first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS IVF index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        print(f"✅ IVF index saved to {index_path}")
        print(f"✅ Metadata saved to {metadata_path}")
    
    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load the IVF index and metadata from files."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS IVF index
        self.index = faiss.read_index(index_path)
        print(f"✅ IVF index loaded from {index_path}")
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        print(f"✅ Metadata loaded from {metadata_path}")
        print(f"📊 IVF index contains {self.index.ntotal} vectors")
        print(f"🔍 Search will probe {self.index.nprobe} clusters")
        
        return self.metadata
    
    def search(self, query_embedding: np.ndarray, k: int = 5, nprobe: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar embeddings using IVF index.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            nprobe: Number of clusters to probe (uses default if None)
            
        Returns:
            Tuple of (scores, indices)
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        # Ensure query is the right shape and type
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype(np.float32)
        
        # Set nprobe if specified
        if nprobe is not None:
            original_nprobe = self.index.nprobe
            self.index.nprobe = min(nprobe, self.nlist)
        
        # Search the IVF index
        scores, indices = self.index.search(query_embedding, k)
        
        # Restore original nprobe if we changed it
        if nprobe is not None:
            self.index.nprobe = original_nprobe
        
        return scores[0], indices[0]
    
    def get_index_info(self) -> Dict[str, Any]:
        """Get detailed information about the IVF index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        info = {
            "index_type": "IVF (Inverted File)",
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "is_trained": getattr(self.index, 'is_trained', True),
            "metric_type": "Inner Product (IP)",
            "nlist": self.index.nlist,
            "nprobe": self.index.nprobe,
            "clusters_used": f"{self.index.nprobe}/{self.index.nlist}",
            "search_efficiency": f"{(self.index.nprobe / self.index.nlist) * 100:.1f}% of clusters searched"
        }
        
        return info
    
    def optimize_search_parameters(self, target_accuracy: float = 0.95) -> None:
        """
        Optimize IVF search parameters for target accuracy.
        
        Args:
            target_accuracy: Target search accuracy (0.0 to 1.0)
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        # Calculate optimal nprobe based on target accuracy
        optimal_nprobe = max(1, int(self.nlist * target_accuracy))
        optimal_nprobe = min(optimal_nprobe, self.nlist)
        
        self.index.nprobe = optimal_nprobe
        print(f"🎯 Optimized nprobe to {optimal_nprobe} for {target_accuracy*100:.1f}% accuracy target")
        print(f"🔍 Will search {optimal_nprobe}/{self.nlist} clusters ({(optimal_nprobe/self.nlist)*100:.1f}%)")

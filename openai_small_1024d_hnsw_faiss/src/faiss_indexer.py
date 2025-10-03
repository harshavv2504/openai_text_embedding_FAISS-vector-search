"""
FAISS HNSW Indexer for OpenAI Small Embeddings
Optimized HNSW (Hierarchical Navigable Small World) index implementation.
Provides fast approximate nearest neighbor search with excellent performance.
"""

import faiss
import numpy as np
import pickle
from typing import List, Tuple, Dict, Any, Optional
import os
import time

class FAISSHNSWIndexer:
    """Optimized FAISS HNSW indexer for OpenAI small embeddings."""
    
    def __init__(self, embedding_dim: int, M: int = 16, ef_construction: int = 200, ef_search: int = 50):
        """
        Initialize the HNSW indexer with optimized parameters.
        
        Args:
            embedding_dim: Dimension of the embedding vectors
            M: Number of bi-directional links created for every new element (default: 16)
            ef_construction: Size of the dynamic candidate list during construction (default: 200)
            ef_search: Size of the dynamic candidate list during search (default: 50)
        """
        self.embedding_dim = embedding_dim
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.index = None
        self.metadata = None
        
        print(f"✅ HNSW Indexer initialized for {embedding_dim}D embeddings")
        print(f"🔧 HNSW Parameters: M={M}, ef_construction={ef_construction}, ef_search={ef_search}")
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict], 
                   index_type: str = "hnsw") -> None:
        """
        Build optimized HNSW index from embeddings.
        
        Args:
            embeddings: Array of embeddings
            metadata: List of metadata for each embedding
            index_type: Type of index (only "hnsw" supported for this specialized class)
        """
        if index_type.lower() != "hnsw":
            raise ValueError("This indexer only supports HNSW index type")
        
        print(f"🔨 Building optimized HNSW index with {len(embeddings)} vectors...")
        print(f"📊 Dataset size: {len(embeddings)} vectors, {self.embedding_dim}D each")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Create HNSW index with optimized parameters
        self.index = faiss.IndexHNSWFlat(self.embedding_dim, self.M, faiss.METRIC_INNER_PRODUCT)
        
        # Set construction parameters for optimal performance
        self.index.hnsw.efConstruction = self.ef_construction
        self.index.hnsw.efSearch = self.ef_search
        
        # Additional HNSW optimizations
        self.index.hnsw.search_bounded_queue = True  # Enable bounded queue for better performance
        
        print(f"🎯 HNSW Configuration:")
        print(f"   - M (connections per node): {self.M}")
        print(f"   - ef_construction: {self.ef_construction}")
        print(f"   - ef_search: {self.ef_search}")
        print(f"   - Metric: Inner Product (for normalized embeddings)")
        
        # Add embeddings to index with timing
        start_time = time.time()
        self.index.add(embeddings)
        build_time = time.time() - start_time
        
        self.metadata = metadata
        
        print(f"✅ HNSW index built successfully!")
        print(f"📊 Index contains {self.index.ntotal} vectors")
        print(f"⏱️ Build time: {build_time:.2f} seconds")
        print(f"🚀 Ready for fast approximate search")
    
    def save_index(self, index_path: str, metadata_path: str) -> None:
        """Save the HNSW index and metadata to files."""
        if self.index is None:
            raise ValueError("No index to save. Build an index first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS HNSW index
        faiss.write_index(self.index, index_path)
        
        # Save metadata with HNSW parameters
        metadata_with_config = {
            'chunks': self.metadata,
            'hnsw_config': {
                'M': self.M,
                'ef_construction': self.ef_construction,
                'ef_search': self.ef_search,
                'embedding_dim': self.embedding_dim
            }
        }
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata_with_config, f)
        
        print(f"✅ HNSW index saved to {index_path}")
        print(f"✅ Metadata with HNSW config saved to {metadata_path}")
    
    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load the HNSW index and metadata from files."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"HNSW index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS HNSW index
        self.index = faiss.read_index(index_path)
        
        # Load metadata and HNSW configuration
        with open(metadata_path, 'rb') as f:
            loaded_data = pickle.load(f)
        
        # Handle both old and new metadata formats
        if isinstance(loaded_data, dict) and 'chunks' in loaded_data:
            self.metadata = loaded_data['chunks']
            hnsw_config = loaded_data.get('hnsw_config', {})
            print(f"✅ HNSW index loaded from {index_path}")
            print(f"✅ Metadata loaded from {metadata_path}")
            print(f"📊 Index contains {self.index.ntotal} vectors")
            print(f"🔧 HNSW Config: M={hnsw_config.get('M', 'Unknown')}, ef_search={hnsw_config.get('ef_search', 'Unknown')}")
        else:
            # Legacy format
            self.metadata = loaded_data
            print(f"✅ HNSW index loaded from {index_path}")
            print(f"✅ Metadata loaded from {metadata_path}")
            print(f"📊 Index contains {self.index.ntotal} vectors")
        
        return self.metadata
    
    def search(self, query_embedding: np.ndarray, k: int = 5, ef_search: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar embeddings using HNSW.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            ef_search: Override ef_search parameter for this query (optional)
            
        Returns:
            Tuple of (scores, indices)
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        # Ensure query is the right shape and type
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype(np.float32)
        
        # Set ef_search if provided
        if ef_search is not None:
            original_ef = self.index.hnsw.efSearch
            self.index.hnsw.efSearch = ef_search
        
        try:
            # Search the HNSW index
            scores, indices = self.index.search(query_embedding, k)
            return scores[0], indices[0]
        finally:
            # Restore original ef_search if it was changed
            if ef_search is not None:
                self.index.hnsw.efSearch = original_ef
    
    def search_with_timing(self, query_embedding: np.ndarray, k: int = 5, ef_search: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Search for similar embeddings with timing information.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            ef_search: Override ef_search parameter for this query (optional)
            
        Returns:
            Tuple of (scores, indices, search_time_ms)
        """
        start_time = time.time()
        scores, indices = self.search(query_embedding, k, ef_search)
        search_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        return scores, indices, search_time
    
    def get_index_info(self) -> Dict[str, Any]:
        """Get comprehensive information about the HNSW index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        info = {
            "index_type": "HNSW (Hierarchical Navigable Small World)",
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "is_trained": getattr(self.index, 'is_trained', True),
            "metric_type": "Inner Product (for normalized embeddings)",
            "hnsw_M": self.index.hnsw.M,
            "hnsw_efConstruction": self.index.hnsw.efConstruction,
            "hnsw_efSearch": self.index.hnsw.efSearch,
            "search_bounded_queue": getattr(self.index.hnsw, 'search_bounded_queue', False)
        }
        
        return info
    
    def optimize_for_search(self, ef_search: int = 100) -> None:
        """
        Optimize the HNSW index for search performance.
        
        Args:
            ef_search: Higher values give better recall but slower search
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        self.index.hnsw.efSearch = ef_search
        print(f"🔧 HNSW search optimized with ef_search={ef_search}")
    
    def get_search_performance_stats(self, test_queries: List[np.ndarray], k: int = 5) -> Dict[str, float]:
        """
        Get performance statistics for the HNSW index.
        
        Args:
            test_queries: List of query embeddings to test
            k: Number of results per query
            
        Returns:
            Dictionary with performance statistics
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        search_times = []
        
        for query in test_queries:
            _, _, search_time = self.search_with_timing(query, k)
            search_times.append(search_time)
        
        return {
            "avg_search_time_ms": np.mean(search_times),
            "min_search_time_ms": np.min(search_times),
            "max_search_time_ms": np.max(search_times),
            "std_search_time_ms": np.std(search_times),
            "total_queries": len(test_queries)
        }

# Backward compatibility alias
FAISSIndexer = FAISSHNSWIndexer

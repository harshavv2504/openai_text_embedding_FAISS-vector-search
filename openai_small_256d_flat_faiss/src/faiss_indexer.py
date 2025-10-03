"""
FAISS Flat Indexer for OpenAI Small 256D Embeddings
Handles FAISS flat index creation, management, and search operations for 256D vectors.
Optimized for exact similarity search with maximum accuracy.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple, Optional


class FAISSIndexer:
    def __init__(self, embedding_dim: int = 256):
        """
        Initialize FAISS flat indexer for OpenAI Small 256D embeddings.
        
        Args:
            embedding_dim: Dimension of embeddings (256 for ultra-fast configuration)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = None
        print(f"✅ FAISS Flat Indexer initialized for {embedding_dim}D embeddings (OpenAI Small 256D)")

    def build_flat_index(self, embeddings: np.ndarray, metadata: List[Dict]) -> faiss.Index:
        """
        Build FAISS flat index from 256D embeddings for exact similarity search.
        
        Args:
            embeddings: Array of 256D embeddings
            metadata: List of metadata dictionaries for each embedding
            
        Returns:
            Built FAISS flat index
        """
        print(f"🔄 Building FLAT index for {len(embeddings)} 256D embeddings...")
        print(f"🎯 Using exact similarity search for maximum accuracy")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Normalize embeddings for better similarity search
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms
        
        # Flat index for exact search (Inner Product for normalized vectors)
        index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Add embeddings to index
        print(f"🔄 Adding {len(embeddings)} 256D vectors to flat index...")
        index.add(embeddings)
        
        # Store metadata
        self.index = index
        self.metadata = metadata
        
        print(f"✅ FLAT index built successfully!")
        print(f"📊 Index size: {index.ntotal} vectors")
        print(f"🎯 Embedding dimensions: {self.embedding_dim}D (ultra-fast)")
        print(f"🔍 Search type: Exact similarity search")
        print(f"📈 Accuracy: 100% (exact results)")
        print(f"💾 Memory usage: ~{self._estimate_memory_usage(index):.2f} MB")
        
        return index

    def save_index(self, index_path: str, metadata_path: str):
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save. Build an index first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        print(f"✅ 256D Index saved to: {index_path}")
        print(f"✅ Metadata saved to: {metadata_path}")

    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load FAISS index and metadata from disk."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        print(f"✅ 256D Index loaded from: {index_path}")
        print(f"✅ Metadata loaded from: {metadata_path}")
        print(f"📊 Index contains {self.index.ntotal} 256D vectors")
        
        return self.metadata

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """
        Search for similar embeddings in the 256D flat index using exact similarity search.
        
        Args:
            query_embedding: Query embedding vector (256D)
            k: Number of results to return
            
        Returns:
            List of search results with scores and metadata
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        # Ensure query embedding is the right shape and type
        query_embedding = query_embedding.astype(np.float32)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Normalize query embedding
        norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        query_embedding = query_embedding / norm
        
        # Search the flat index using exact similarity
        scores, indices = self.index.search(query_embedding, k)
        
        # Prepare results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx != -1:  # Valid result
                result = {
                    'rank': i + 1,
                    'score': float(score),
                    'text': self.metadata[idx]['text'],
                    'section': self.metadata[idx]['section'],
                    'document_type': self.metadata[idx]['document_type']
                }
                results.append(result)
        
        return results

    def get_index_info(self) -> Dict[str, any]:
        """Get information about the current 256D flat index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        info = {
            "index_type": "IndexFlatIP",
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "memory_usage_mb": self._estimate_memory_usage(self.index),
            "metadata_count": len(self.metadata) if self.metadata else 0,
            "optimization": "256D ultra-fast flat configuration",
            "search_type": "Exact similarity search",
            "accuracy": "100% (exact results)"
        }
        
        return info

    def _estimate_memory_usage(self, index: faiss.Index) -> float:
        """Estimate memory usage of the 256D flat index in MB."""
        # Basic estimation for flat index
        base_size = index.ntotal * self.embedding_dim * 4  # 4 bytes per float32
        return base_size / (1024 * 1024)

    def optimize_for_speed(self) -> Dict[str, any]:
        """Optimize flat index parameters specifically for 256D speed."""
        if self.index is None:
            return {"error": "No index loaded"}
        
        optimization_results = {
            "index_type": "Flat",
            "optimization": "Already optimal for 256D exact search"
        }
        
        print(f"🎯 Flat index already optimized for 256D ultra-fast performance!")
        return optimization_results

    def benchmark_search_speed(self, query_embedding: np.ndarray, 
                             k_values: List[int] = None, num_trials: int = 100) -> Dict:
        """Benchmark search speed for 256D embeddings."""
        if k_values is None:
            k_values = [1, 3, 5, 10]
        
        if self.index is None:
            return {"error": "No index loaded"}
        
        print(f"🚀 Benchmarking 256D search speed...")
        
        import time
        
        benchmark_results = {}
        
        for k in k_values:
            times = []
            
            for _ in range(num_trials):
                start_time = time.time()
                self.search(query_embedding, k=k)
                end_time = time.time()
                times.append((end_time - start_time) * 1000)  # Convert to ms
            
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            
            benchmark_results[f"k_{k}"] = {
                "avg_time_ms": avg_time,
                "min_time_ms": min_time,
                "max_time_ms": max_time,
                "queries_per_second": 1000 / avg_time
            }
            
            print(f"   k={k}: {avg_time:.2f}ms avg, {1000/avg_time:.1f} queries/sec")
        
        benchmark_results["embedding_dim"] = self.embedding_dim
        benchmark_results["index_type"] = type(self.index).__name__
        benchmark_results["total_vectors"] = self.index.ntotal
        
        return benchmark_results


if __name__ == "__main__":
    # Test the FAISS flat indexer for 256D
    print("🧪 Testing OpenAI Small 256D FAISS Flat Indexer...")
    
    # Create sample 256D embeddings and metadata
    np.random.seed(42)
    sample_embeddings = np.random.randn(100, 256).astype(np.float32)
    
    sample_metadata = [
        {
            'text': f"Sample 256D text chunk {i}",
            'section': f"Section {i % 5}",
            'document_type': 'test'
        }
        for i in range(100)
    ]
    
    # Test indexer
    indexer = FAISSIndexer(embedding_dim=256)
    
    # Test flat index for 256D
    print(f"\n🔄 Testing FLAT index for 256D...")
    
    # Build flat index
    index = indexer.build_flat_index(sample_embeddings, sample_metadata)
    
    # Optimize for speed
    optimization = indexer.optimize_for_speed()
    print(f"🎯 Optimization: {optimization.get('optimization', 'N/A')}")
    
    # Test search
    query_embedding = np.random.randn(256).astype(np.float32)
    
    results = indexer.search(query_embedding, k=5)
    
    print(f"📊 Search results for FLAT (256D):")
    for result in results[:3]:
        print(f"  Rank {result['rank']}: Score {result['score']:.4f} - {result['text']}")
    
    # Benchmark speed
    benchmark = indexer.benchmark_search_speed(query_embedding, num_trials=10)
    print(f"🚀 Speed benchmark: {benchmark['k_5']['avg_time_ms']:.2f}ms avg for k=5")
    
    # Get index info
    info = indexer.get_index_info()
    print(f"📋 Index info: {info['optimization']}, {info['memory_usage_mb']:.2f}MB")
    
    print(f"\n✅ OpenAI Small 256D FAISS Flat Indexer test completed!")
    print(f"🎯 Optimized for ultra-fast 256D exact search performance!")

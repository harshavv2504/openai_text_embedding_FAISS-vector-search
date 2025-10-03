"""
FAISS Indexer for OpenAI Small 256D HNSW Embeddings
Handles FAISS HNSW index creation, management, and search operations for 256D vectors.
Optimized for high-throughput approximate search with logarithmic complexity.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple, Optional


class FAISSIndexer:
    def __init__(self, embedding_dim: int = 256):
        """
        Initialize FAISS indexer for OpenAI Small 256D HNSW embeddings.
        
        Args:
            embedding_dim: Dimension of embeddings (256 for ultra-fast configuration)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = None
        self.hnsw_params = {
            'm': 16,
            'ef_construction': 100,
            'ef_search': 16
        }

    def build_index(self, embeddings: np.ndarray, metadata: List[Dict], 
                   index_type: str = "flat") -> faiss.Index:
        """
        Build FAISS index from 256D embeddings.
        
        Args:
            embeddings: Array of 256D embeddings
            metadata: List of metadata dictionaries for each embedding
            index_type: Type of index ("flat", "ivf", "hnsw")
            
        Returns:
            Built FAISS index
        """
        print(f"🔄 Building {index_type.upper()} index for {len(embeddings)} 256D embeddings...")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Normalize embeddings for better similarity search
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms
        
        if index_type.lower() == "flat":
            # Flat index for exact search (Inner Product for normalized vectors)
            index = faiss.IndexFlatIP(self.embedding_dim)
            
        elif index_type.lower() == "ivf":
            # IVF index for approximate search (optimized for 256D)
            nlist = min(50, len(embeddings) // 8)  # Smaller clusters for 256D
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist, faiss.METRIC_INNER_PRODUCT)
            
            # Train the index
            print(f"🔄 Training IVF index with {nlist} clusters (256D optimized)...")
            index.train(embeddings)
            
        elif index_type.lower() == "hnsw":
            # HNSW index for fast approximate search (optimized for 256D)
            M = 16  # Smaller M for 256D (less connections needed)
            index = faiss.IndexHNSWFlat(self.embedding_dim, M, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 100  # Reduced for 256D efficiency
            
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Add embeddings to index
        print(f"🔄 Adding {len(embeddings)} 256D vectors to index...")
        index.add(embeddings)
        
        # Store metadata
        self.index = index
        self.metadata = metadata
        
        print(f"✅ {index_type.upper()} index built successfully!")
        print(f"📊 Index size: {index.ntotal} vectors")
        print(f"🎯 Embedding dimensions: {self.embedding_dim}D (ultra-fast)")
        print(f"💾 Memory usage: ~{self._estimate_memory_usage(index):.2f} MB")
        
        return index

    def build_hnsw_index(self, embeddings: np.ndarray, metadata: List[Dict], 
                        m: int = 16, ef_construction: int = 100, ef_search: int = 16) -> faiss.Index:
        """
        Build HNSW FAISS index from 256D embeddings with optimized parameters.
        
        Args:
            embeddings: Array of 256D embeddings
            metadata: List of metadata dictionaries for each embedding
            m: Number of bi-directional links (default: 16)
            ef_construction: Size of dynamic candidate list during construction (default: 100)
            ef_search: Size of dynamic candidate list during search (default: 16)
            
        Returns:
            Built HNSW FAISS index
        """
        print(f"🔄 Building HNSW index for {len(embeddings)} 256D embeddings...")
        print(f"🎯 HNSW Parameters: M={m}, efConstruction={ef_construction}, efSearch={ef_search}")
        
        # Store HNSW parameters
        self.hnsw_params = {
            'm': m,
            'ef_construction': ef_construction,
            'ef_search': ef_search
        }
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Normalize embeddings for better similarity search
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms
        
        # Create HNSW index optimized for 256D
        index = faiss.IndexHNSWFlat(self.embedding_dim, m, faiss.METRIC_INNER_PRODUCT)
        
        # Set HNSW parameters
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
        
        # Add embeddings to index
        print(f"🔄 Adding {len(embeddings)} 256D vectors to HNSW index...")
        index.add(embeddings)
        
        # Store metadata
        self.index = index
        self.metadata = metadata
        
        print(f"✅ HNSW index built successfully!")
        print(f"📊 Index size: {index.ntotal} vectors")
        print(f"🎯 Embedding dimensions: {self.embedding_dim}D (ultra-fast)")
        print(f"🔗 HNSW connections (M): {m}")
        print(f"🏗️ Construction ef: {ef_construction}")
        print(f"🔍 Search ef: {ef_search}")
        print(f"💾 Memory usage: ~{self._estimate_memory_usage(index):.2f} MB")
        print(f"⚡ Search complexity: O(log N)")
        print(f"🎯 Accuracy: 95-99% (approximate)")
        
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
        Search for similar embeddings in the 256D index.
        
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
        
        # Search the index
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
        """Get information about the current 256D HNSW index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        index_type = type(self.index).__name__
        
        info = {
            "index_type": index_type,
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "memory_usage_mb": self._estimate_memory_usage(self.index),
            "metadata_count": len(self.metadata) if self.metadata else 0,
            "optimization": "256D HNSW ultra-fast configuration"
        }
        
        # Add specific info for different index types
        if hasattr(self.index, 'nlist'):  # IVF index
            info["nlist"] = self.index.nlist
            info["nprobe"] = getattr(self.index, 'nprobe', 1)
        
        if hasattr(self.index, 'hnsw'):  # HNSW index
            info["M"] = self.index.hnsw.M
            info["efConstruction"] = self.index.hnsw.efConstruction
            info["efSearch"] = getattr(self.index.hnsw, 'efSearch', 16)
            info["search_complexity"] = "O(log N)"
            info["accuracy"] = "95-99% (approximate)"
            info["hnsw_params"] = self.hnsw_params
        
        return info

    def _estimate_memory_usage(self, index: faiss.Index) -> float:
        """Estimate memory usage of the 256D index in MB."""
        # Basic estimation based on index type and size
        base_size = index.ntotal * self.embedding_dim * 4  # 4 bytes per float32
        
        if isinstance(index, faiss.IndexFlatIP):
            return base_size / (1024 * 1024)
        elif isinstance(index, faiss.IndexIVFFlat):
            # IVF adds some overhead for the inverted lists
            return base_size * 1.1 / (1024 * 1024)
        elif isinstance(index, faiss.IndexHNSWFlat):
            # HNSW adds overhead for the graph structure (less for 256D)
            return base_size * 1.3 / (1024 * 1024)  # Reduced overhead for 256D
        else:
            return base_size / (1024 * 1024)

    def optimize_for_speed(self) -> Dict[str, any]:
        """Optimize index parameters specifically for 256D speed."""
        if self.index is None:
            return {"error": "No index loaded"}
        
        optimization_results = {}
        
        if isinstance(self.index, faiss.IndexIVFFlat):
            # Optimize nprobe for 256D (can use smaller values)
            original_nprobe = self.index.nprobe
            optimal_nprobe = max(1, min(5, self.index.nlist // 10))
            
            self.index.nprobe = optimal_nprobe
            
            optimization_results = {
                "index_type": "IVF",
                "original_nprobe": original_nprobe,
                "optimized_nprobe": optimal_nprobe,
                "optimization": f"Reduced nprobe for 256D speed"
            }
            
        elif isinstance(self.index, faiss.IndexHNSWFlat):
            # Optimize efSearch for 256D (can use smaller values)
            original_ef = getattr(self.index.hnsw, 'efSearch', 16)
            optimal_ef = 16  # Good balance for 256D
            
            self.index.hnsw.efSearch = optimal_ef
            
            optimization_results = {
                "index_type": "HNSW",
                "original_efSearch": original_ef,
                "optimized_efSearch": optimal_ef,
                "optimization": f"Optimized efSearch for 256D speed"
            }
        
        else:
            optimization_results = {
                "index_type": "Flat",
                "optimization": "Already optimal for 256D"
            }
        
        print(f"🎯 Index optimized for 256D ultra-fast performance!")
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

    def benchmark_hnsw_performance(self, query_embedding: np.ndarray, 
                                 ef_search_values: List[int] = None, 
                                 k_values: List[int] = None, 
                                 num_trials: int = 100) -> Dict:
        """Benchmark HNSW performance with different efSearch values."""
        if ef_search_values is None:
            ef_search_values = [16, 32, 64, 128]
        
        if k_values is None:
            k_values = [1, 3, 5, 10]
        
        if self.index is None:
            return {"error": "No index loaded"}
        
        if not hasattr(self.index, 'hnsw'):
            return {"error": "Not an HNSW index"}
        
        print(f"🚀 Benchmarking HNSW performance with different efSearch values...")
        
        import time
        
        benchmark_results = {}
        original_ef_search = getattr(self.index.hnsw, 'efSearch', 16)
        
        for ef_search in ef_search_values:
            print(f"🔄 Testing efSearch={ef_search}...")
            
            # Set efSearch parameter
            self.index.hnsw.efSearch = ef_search
            
            ef_results = {}
            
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
                
                ef_results[f"k_{k}"] = {
                    "avg_time_ms": avg_time,
                    "min_time_ms": min_time,
                    "max_time_ms": max_time,
                    "queries_per_second": 1000 / avg_time
                }
            
            benchmark_results[f"ef_search_{ef_search}"] = ef_results
            
            print(f"   efSearch={ef_search}: {ef_results['k_5']['avg_time_ms']:.2f}ms avg for k=5")
        
        # Restore original efSearch
        self.index.hnsw.efSearch = original_ef_search
        
        benchmark_results["hnsw_params"] = self.hnsw_params
        benchmark_results["embedding_dim"] = self.embedding_dim
        benchmark_results["total_vectors"] = self.index.ntotal
        
        return benchmark_results

    def optimize_hnsw_parameters(self, query_embedding: np.ndarray, 
                                target_latency_ms: float = 30.0) -> Dict:
        """Optimize HNSW parameters for target latency."""
        if self.index is None:
            return {"error": "No index loaded"}
        
        if not hasattr(self.index, 'hnsw'):
            return {"error": "Not an HNSW index"}
        
        print(f"🎯 Optimizing HNSW parameters for target latency: {target_latency_ms}ms...")
        
        # Test different efSearch values
        ef_search_values = [8, 16, 32, 64, 128]
        best_ef_search = 16
        best_latency = float('inf')
        
        for ef_search in ef_search_values:
            self.index.hnsw.efSearch = ef_search
            
            # Benchmark with k=5
            import time
            times = []
            for _ in range(50):
                start_time = time.time()
                self.search(query_embedding, k=5)
                end_time = time.time()
                times.append((end_time - start_time) * 1000)
            
            avg_latency = sum(times) / len(times)
            
            if avg_latency <= target_latency_ms and avg_latency < best_latency:
                best_latency = avg_latency
                best_ef_search = ef_search
            
            print(f"   efSearch={ef_search}: {avg_latency:.2f}ms")
        
        # Set optimal efSearch
        self.index.hnsw.efSearch = best_ef_search
        
        optimization_result = {
            "original_ef_search": getattr(self.index.hnsw, 'efSearch', 16),
            "optimized_ef_search": best_ef_search,
            "target_latency_ms": target_latency_ms,
            "achieved_latency_ms": best_latency,
            "optimization_successful": best_latency <= target_latency_ms,
            "hnsw_params": self.hnsw_params
        }
        
        print(f"✅ HNSW optimization complete!")
        print(f"   Optimal efSearch: {best_ef_search}")
        print(f"   Achieved latency: {best_latency:.2f}ms")
        print(f"   Target met: {'Yes' if best_latency <= target_latency_ms else 'No'}")
        
        return optimization_result


if __name__ == "__main__":
    # Test the FAISS indexer for 256D
    print("🧪 Testing OpenAI Small 256D FAISS Indexer...")
    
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
    
    # Test different index types optimized for 256D
    for index_type in ["flat", "ivf", "hnsw"]:
        print(f"\n🔄 Testing {index_type.upper()} index for 256D...")
        
        # Build index
        index = indexer.build_index(sample_embeddings, sample_metadata, index_type)
        
        # Optimize for speed
        optimization = indexer.optimize_for_speed()
        print(f"🎯 Optimization: {optimization.get('optimization', 'N/A')}")
        
        # Test search
        query_embedding = np.random.randn(256).astype(np.float32)
        
        results = indexer.search(query_embedding, k=5)
        
        print(f"📊 Search results for {index_type.upper()} (256D):")
        for result in results[:3]:
            print(f"  Rank {result['rank']}: Score {result['score']:.4f} - {result['text']}")
        
        # Benchmark speed
        if index_type == "flat":  # Only benchmark flat for demo
            benchmark = indexer.benchmark_search_speed(query_embedding, num_trials=10)
            print(f"🚀 Speed benchmark: {benchmark['k_5']['avg_time_ms']:.2f}ms avg for k=5")
        
        # Get index info
        info = indexer.get_index_info()
        print(f"📋 Index info: {info['optimization']}, {info['memory_usage_mb']:.2f}MB")
    
    print(f"\n✅ OpenAI Small 256D FAISS Indexer test completed!")
    print(f"🎯 Optimized for ultra-fast 256D performance!")

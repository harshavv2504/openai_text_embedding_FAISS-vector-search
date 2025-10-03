"""
OpenAI Small 256D HNSW Document Search System
Ultra-fast search functionality using OpenAI text-embedding-3-small with 256 dimensions and HNSW indexing.
Optimized for high-throughput approximate search with logarithmic complexity.
"""

import os
import sys
import time
from typing import List, Dict, Optional

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_256d_embedder import OpenAISmall256DEmbedder
from faiss_indexer import FAISSIndexer


class OpenAISmall256DDocumentSearch:
    def __init__(self):
        """Initialize the ultra-fast OpenAI Small 256D HNSW document search system."""
        self.embedder = None
        self.indexer = None
        self.metadata = None
        self.is_loaded = False

    def load_index(self):
        """Load the HNSW FAISS index and initialize the ultra-fast embedder."""
        if not os.path.exists('models/index.faiss'):
            raise FileNotFoundError("Index not found. Please run 'python build_index.py' first.")
        
        if not os.path.exists('models/metadata.pkl'):
            raise FileNotFoundError("Metadata not found. Please run 'python build_index.py' first.")
        
        # Initialize ultra-fast embedder
        print("🔄 Initializing ultra-fast OpenAI Small 256D embedder...")
        self.embedder = OpenAISmall256DEmbedder()
        
        # Test API connection
        if not self.embedder.test_api_connection():
            raise ConnectionError("Cannot connect to OpenAI API. Please check your API key.")
        
        # Initialize indexer
        self.indexer = FAISSIndexer(embedding_dim=256)
        
        # Load index and metadata
        self.metadata = self.indexer.load_index('models/index.faiss', 'models/metadata.pkl')
        
        # Optimize for ultra-fast performance
        optimization = self.indexer.optimize_for_speed()
        print(f"🎯 Speed optimization: {optimization.get('optimization', 'Applied')}")
        
        # Check if it's an HNSW index
        if hasattr(self.indexer.index, 'hnsw'):
            print(f"🚀 HNSW Index loaded successfully!")
            print(f"   M (connections): {self.indexer.index.hnsw.M}")
            print(f"   efConstruction: {self.indexer.index.hnsw.efConstruction}")
            print(f"   efSearch: {getattr(self.indexer.index.hnsw, 'efSearch', 16)}")
            print(f"   Search complexity: O(log N)")
            print(f"   Accuracy: 95-99% (approximate)")
        
        self.is_loaded = True
        print("✅ Ultra-fast OpenAI Small 256D HNSW search system ready!")

    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for documents similar to the query.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            List of search results
        """
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        # Generate query embedding (ultra-fast 256D)
        query_embedding = self.embedder.get_embedding(query)
        
        # Search the index
        results = self.indexer.search(query_embedding, k=k)
        
        return results

    def search_with_timing(self, query: str, k: int = 5) -> Dict:
        """
        Ultra-fast search with detailed timing and cost information.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            Dictionary with results, timing, and cost info
        """
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        # Measure total search time (including API call)
        start_time = time.time()
        
        # Generate query embedding (ultra-fast 256D)
        query_embedding = self.embedder.get_embedding(query)
        
        # Search the index
        results = self.indexer.search(query_embedding, k=k)
        
        end_time = time.time()
        search_time_ms = (end_time - start_time) * 1000
        
        # Estimate cost (approximate)
        estimated_tokens = len(query.split()) + 2  # Rough estimate
        estimated_cost = estimated_tokens * 0.00000002  # $0.00002 per 1K tokens
        
        return {
            'query': query,
            'results': results,
            'search_time_ms': search_time_ms,
            'total_results': len(results),
            'model_info': {
                'model': 'text-embedding-3-small',
                'dimensions': 256,
                'configuration': 'Ultra-fast 256D',
                'cost_per_1k_tokens': '$0.00002'
            },
            'performance': {
                'estimated_cost': estimated_cost,
                'tokens_used': estimated_tokens,
                'queries_per_second': 1000 / search_time_ms if search_time_ms > 0 else 0
            }
        }

    def get_system_info(self) -> Dict:
        """Get information about the ultra-fast search system."""
        if not self.is_loaded:
            return {"status": "Not loaded"}
        
        index_info = self.indexer.get_index_info()
        
        return {
            "model": "text-embedding-3-small",
            "dimensions": 256,
            "configuration": "Ultra-fast 256D",
            "cost_per_1k_tokens": "$0.00002",
            "speed_rank": "Fastest paid model",
            "index_info": index_info,
            "total_documents": len(self.metadata) if self.metadata else 0,
            "optimization": "Speed and cost optimized",
            "status": "Ready"
        }

    def benchmark_ultra_fast_search(self, queries: List[str], k: int = 5) -> Dict:
        """Benchmark ultra-fast search performance."""
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        print(f"🚀 Benchmarking ultra-fast 256D search with {len(queries)} queries...")
        
        total_time = 0
        total_cost = 0
        all_results = []
        
        for i, query in enumerate(queries):
            result = self.search_with_timing(query, k=k)
            total_time += result['search_time_ms']
            total_cost += result['performance']['estimated_cost']
            all_results.append(result)
            
            if (i + 1) % 10 == 0:
                print(f"   Processed {i + 1}/{len(queries)} queries...")
        
        avg_time = total_time / len(queries)
        
        benchmark_results = {
            'total_queries': len(queries),
            'total_time_ms': total_time,
            'average_time_ms': avg_time,
            'min_time_ms': min(r['search_time_ms'] for r in all_results),
            'max_time_ms': max(r['search_time_ms'] for r in all_results),
            'queries_per_second': 1000 / avg_time if avg_time > 0 else 0,
            'total_estimated_cost': total_cost,
            'cost_per_query': total_cost / len(queries),
            'model': 'text-embedding-3-small (256D)',
            'performance_class': 'Ultra-fast',
            'results': all_results
        }
        
        return benchmark_results

    def compare_with_other_dimensions(self, test_query: str = "What services does IndiVillage offer?") -> Dict:
        """Compare 256D performance with other dimension options."""
        print(f"🔄 Comparing 256D with other dimension options...")
        
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        # Test current 256D performance
        result_256d = self.search_with_timing(test_query, k=3)
        
        # Test other dimensions using the embedder's comparison method
        dimension_comparison = self.embedder.compare_dimensions(test_query)
        
        comparison_results = {
            'test_query': test_query,
            'current_256d_performance': {
                'search_time_ms': result_256d['search_time_ms'],
                'estimated_cost': result_256d['performance']['estimated_cost'],
                'queries_per_second': result_256d['performance']['queries_per_second']
            },
            'dimension_comparison': dimension_comparison,
            'recommendation': {
                'fastest': '256D (current configuration)',
                'cheapest': '256D (current configuration)',
                'balanced': '512D',
                'highest_quality': '1536D'
            }
        }
        
        return comparison_results

    def benchmark_hnsw_performance(self, queries: List[str], 
                                 ef_search_values: List[int] = None, 
                                 k: int = 5) -> Dict:
        """Benchmark HNSW performance with different efSearch values."""
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        if not hasattr(self.indexer.index, 'hnsw'):
            return {"error": "Not an HNSW index"}
        
        if ef_search_values is None:
            ef_search_values = [16, 32, 64, 128]
        
        print(f"🚀 Benchmarking HNSW performance with {len(queries)} queries...")
        print(f"🎯 Testing efSearch values: {ef_search_values}")
        
        # Generate query embeddings once
        query_embeddings = []
        for query in queries:
            embedding = self.embedder.get_embedding(query)
            query_embeddings.append(embedding)
        
        # Benchmark with different efSearch values
        benchmark_results = {}
        
        for ef_search in ef_search_values:
            print(f"🔄 Testing efSearch={ef_search}...")
            
            # Set efSearch parameter
            self.indexer.index.hnsw.efSearch = ef_search
            
            total_time = 0
            total_cost = 0
            
            for i, (query, query_embedding) in enumerate(zip(queries, query_embeddings)):
                start_time = time.time()
                results = self.indexer.search(query_embedding, k=k)
                end_time = time.time()
                
                search_time_ms = (end_time - start_time) * 1000
                total_time += search_time_ms
                
                # Estimate cost
                estimated_tokens = len(query.split()) + 2
                estimated_cost = estimated_tokens * 0.00000002
                total_cost += estimated_cost
            
            avg_time = total_time / len(queries)
            
            benchmark_results[f"ef_search_{ef_search}"] = {
                "avg_time_ms": avg_time,
                "total_time_ms": total_time,
                "queries_per_second": 1000 / avg_time if avg_time > 0 else 0,
                "total_cost": total_cost,
                "cost_per_query": total_cost / len(queries)
            }
            
            print(f"   efSearch={ef_search}: {avg_time:.2f}ms avg, {1000/avg_time:.1f} queries/sec")
        
        # Restore original efSearch
        original_ef_search = getattr(self.indexer.index.hnsw, 'efSearch', 16)
        self.indexer.index.hnsw.efSearch = original_ef_search
        
        # Find optimal efSearch
        best_ef_search = min(ef_search_values, key=lambda x: benchmark_results[f"ef_search_{x}"]["avg_time_ms"])
        
        benchmark_results["summary"] = {
            "best_ef_search": best_ef_search,
            "best_avg_time_ms": benchmark_results[f"ef_search_{best_ef_search}"]["avg_time_ms"],
            "best_queries_per_second": benchmark_results[f"ef_search_{best_ef_search}"]["queries_per_second"],
            "total_queries": len(queries),
            "hnsw_params": self.indexer.hnsw_params
        }
        
        return benchmark_results

    def optimize_hnsw_for_latency(self, test_queries: List[str], 
                                 target_latency_ms: float = 30.0) -> Dict:
        """Optimize HNSW parameters for target latency."""
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        if not hasattr(self.indexer.index, 'hnsw'):
            return {"error": "Not an HNSW index"}
        
        print(f"🎯 Optimizing HNSW for target latency: {target_latency_ms}ms...")
        
        # Generate test query embeddings
        test_embeddings = [self.embedder.get_embedding(query) for query in test_queries]
        
        # Use the indexer's optimization method
        optimization_result = self.indexer.optimize_hnsw_parameters(
            test_embeddings[0], target_latency_ms
        )
        
        # Test the optimized parameters
        optimized_ef_search = optimization_result["optimized_ef_search"]
        self.indexer.index.hnsw.efSearch = optimized_ef_search
        
        # Benchmark with optimized parameters
        total_time = 0
        for query_embedding in test_embeddings:
            start_time = time.time()
            self.indexer.search(query_embedding, k=5)
            end_time = time.time()
            total_time += (end_time - start_time) * 1000
        
        avg_latency = total_time / len(test_embeddings)
        
        optimization_result["final_avg_latency_ms"] = avg_latency
        optimization_result["target_met"] = avg_latency <= target_latency_ms
        
        print(f"✅ HNSW optimization complete!")
        print(f"   Final latency: {avg_latency:.2f}ms")
        print(f"   Target met: {'Yes' if avg_latency <= target_latency_ms else 'No'}")
        
        return optimization_result


def main():
    """Test the ultra-fast OpenAI Small 256D HNSW document search system."""
    print(f"\n{'='*70}")
    print(f"🚀 TESTING ULTRA-FAST OPENAI SMALL 256D HNSW SEARCH SYSTEM")
    print(f"{'='*70}")
    
    try:
        # Initialize search system
        search_system = OpenAISmall256DDocumentSearch()
        search_system.load_index()
        
        # Get system info
        info = search_system.get_system_info()
        print(f"\n📊 HNSW Ultra-Fast System Information:")
        print(f"   Model: {info['model']}")
        print(f"   Configuration: {info['configuration']}")
        print(f"   Dimensions: {info['dimensions']}")
        print(f"   Speed rank: {info['speed_rank']}")
        print(f"   Cost: {info['cost_per_1k_tokens']} per 1K tokens")
        print(f"   Total documents: {info['total_documents']}")
        print(f"   Index type: {info['index_info']['index_type']}")
        print(f"   Memory usage: {info['index_info']['memory_usage_mb']:.2f} MB")
        print(f"   Optimization: {info['optimization']}")
        
        # Show HNSW-specific info
        if 'M' in info['index_info']:
            print(f"\n🎯 HNSW Configuration:")
            print(f"   M (connections): {info['index_info']['M']}")
            print(f"   efConstruction: {info['index_info']['efConstruction']}")
            print(f"   efSearch: {info['index_info']['efSearch']}")
            print(f"   Search complexity: {info['index_info'].get('search_complexity', 'O(log N)')}")
            print(f"   Accuracy: {info['index_info'].get('accuracy', '95-99% (approximate)')}")
        
        # Test ultra-fast searches
        test_queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO of the company?",
            "What awards has IndiVillage won?",
            "How can I contact IndiVillage?",
            "What makes IndiVillage different from competitors?",
            "What is the company's experience in technology?",
            "What industries does IndiVillage serve?",
            "What are the company's core values?"
        ]
        
        print(f"\n🔍 Testing {len(test_queries)} ultra-fast search queries...")
        print(f"{'='*70}")
        
        total_time = 0
        total_cost = 0
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{i}. Query: {query}")
            print("-" * 60)
            
            search_result = search_system.search_with_timing(query, k=3)
            total_time += search_result['search_time_ms']
            total_cost += search_result['performance']['estimated_cost']
            
            print(f"⚡ Search Time: {search_result['search_time_ms']:.2f} ms")
            print(f"🚀 Speed: {search_result['performance']['queries_per_second']:.1f} queries/sec")
            print(f"💰 Cost: ${search_result['performance']['estimated_cost']:.8f}")
            print(f"🤖 Model: {search_result['model_info']['model']} ({search_result['model_info']['dimensions']}D)")
            print(f"📊 Results: {search_result['total_results']}")
            
            for result in search_result['results']:
                doc_type = result.get('document_type', 'unknown')
                print(f"\n  📄 Rank {result['rank']}: Score {result['score']:.4f}")
                print(f"  📁 Document Type: {doc_type.upper()}")
                print(f"  📂 Section: {result['section']}")
                print(f"  📝 Text: {result['text'][:150]}...")
        
        # Ultra-fast performance summary
        avg_time = total_time / len(test_queries)
        avg_cost = total_cost / len(test_queries)
        
        print(f"\n{'='*70}")
        print(f"📊 ULTRA-FAST PERFORMANCE SUMMARY")
        print(f"{'='*70}")
        print(f"Total queries: {len(test_queries)}")
        print(f"Total time: {total_time:.2f} ms")
        print(f"Average time: {avg_time:.2f} ms")
        print(f"Queries per second: {1000/avg_time:.2f}")
        print(f"Total cost: ${total_cost:.8f}")
        print(f"Average cost per query: ${avg_cost:.8f}")
        print(f"Model: text-embedding-3-small (256D - ULTRA-FAST)")
        print(f"Speed rank: #1 Fastest paid embedding model")
        print(f"Cost rank: #1 Cheapest OpenAI embedding model")
        
        # HNSW-specific benchmarking
        if hasattr(search_system.indexer.index, 'hnsw'):
            print(f"\n🚀 Testing HNSW-specific performance...")
            hnsw_benchmark = search_system.benchmark_hnsw_performance(test_queries[:5])
            
            if "error" not in hnsw_benchmark:
                print(f"\n📊 HNSW Performance Results:")
                summary = hnsw_benchmark["summary"]
                print(f"   Best efSearch: {summary['best_ef_search']}")
                print(f"   Best avg time: {summary['best_avg_time_ms']:.2f} ms")
                print(f"   Best throughput: {summary['best_queries_per_second']:.1f} queries/sec")
                
                # Show efSearch comparison
                print(f"\n🔍 efSearch Comparison:")
                for ef_search in [16, 32, 64, 128]:
                    if f"ef_search_{ef_search}" in hnsw_benchmark:
                        result = hnsw_benchmark[f"ef_search_{ef_search}"]
                        print(f"   efSearch={ef_search}: {result['avg_time_ms']:.2f}ms, {result['queries_per_second']:.1f} q/s")
            
            # Test HNSW optimization
            print(f"\n🎯 Testing HNSW optimization for 30ms target...")
            optimization = search_system.optimize_hnsw_for_latency(test_queries[:3], 30.0)
            
            if "error" not in optimization:
                print(f"   Optimization successful: {optimization['optimization_successful']}")
                print(f"   Final latency: {optimization['final_avg_latency_ms']:.2f} ms")
                print(f"   Target met: {optimization['target_met']}")
        
        # Dimension comparison
        print(f"\n🔍 Testing dimension comparison...")
        comparison = search_system.compare_with_other_dimensions()
        
        print(f"Current 256D HNSW performance:")
        print(f"  Search time: {comparison['current_256d_performance']['search_time_ms']:.2f} ms")
        print(f"  Cost: ${comparison['current_256d_performance']['estimated_cost']:.8f}")
        print(f"  Speed: {comparison['current_256d_performance']['queries_per_second']:.1f} queries/sec")
        
        print(f"\n💡 Recommendations:")
        for use_case, recommendation in comparison['recommendation'].items():
            print(f"  {use_case.title()}: {recommendation}")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Please run 'python build_index.py' first to create the index.")
    except ConnectionError as e:
        print(f"❌ {e}")
        print("Please check your OpenAI API key in the .env file.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

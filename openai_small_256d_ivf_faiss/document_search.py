"""
OpenAI Small 256D IVF Document Search System
IVF-optimized search functionality using OpenAI text-embedding-3-small with 256 dimensions.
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
        """Initialize the IVF-optimized OpenAI Small 256D document search system."""
        self.embedder = None
        self.indexer = None
        self.metadata = None
        self.is_loaded = False

    def load_index(self):
        """Load the IVF index and initialize the ultra-fast embedder."""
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
        
        # Optimize for IVF performance
        optimization = self.indexer.optimize_for_speed()
        print(f"🎯 IVF optimization: {optimization.get('optimization', 'Applied')}")
        
        # Display IVF-specific information
        if hasattr(self.indexer, 'index') and hasattr(self.indexer.index, 'nlist'):
            print(f"📊 IVF Configuration:")
            print(f"   nlist (clusters): {self.indexer.index.nlist}")
            print(f"   nprobe (search): {self.indexer.index.nprobe}")
            print(f"   Expected accuracy: 95-99%")
            print(f"   Expected speed: <30ms per query")
        
        self.is_loaded = True
        print("✅ IVF-optimized OpenAI Small 256D search system ready!")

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
        IVF-optimized search with detailed timing and cost information.
        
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
        
        # Search the IVF index
        results = self.indexer.search(query_embedding, k=k)
        
        end_time = time.time()
        search_time_ms = (end_time - start_time) * 1000
        
        # Estimate cost (approximate)
        estimated_tokens = len(query.split()) + 2  # Rough estimate
        estimated_cost = estimated_tokens * 0.00000002  # $0.00002 per 1K tokens
        
        # Get IVF-specific information
        index_info = self.indexer.get_index_info()
        is_ivf = hasattr(self.indexer.index, 'nlist')
        
        return {
            'query': query,
            'results': results,
            'search_time_ms': search_time_ms,
            'total_results': len(results),
            'model_info': {
                'model': 'text-embedding-3-small',
                'dimensions': 256,
                'configuration': 'IVF-optimized 256D',
                'cost_per_1k_tokens': '$0.00002',
                'index_type': 'IVF' if is_ivf else 'Other'
            },
            'performance': {
                'estimated_cost': estimated_cost,
                'tokens_used': estimated_tokens,
                'queries_per_second': 1000 / search_time_ms if search_time_ms > 0 else 0,
                'ivf_optimized': is_ivf,
                'expected_accuracy': '95-99%' if is_ivf else '100%'
            },
            'ivf_info': {
                'nlist': index_info.get('nlist', 'N/A') if is_ivf else 'N/A',
                'nprobe': index_info.get('nprobe', 'N/A') if is_ivf else 'N/A',
                'clustered_search': is_ivf
            } if is_ivf else {}
        }

    def get_system_info(self) -> Dict:
        """Get information about the IVF-optimized search system."""
        if not self.is_loaded:
            return {"status": "Not loaded"}
        
        index_info = self.indexer.get_index_info()
        is_ivf = hasattr(self.indexer.index, 'nlist')
        
        return {
            "model": "text-embedding-3-small",
            "dimensions": 256,
            "configuration": "IVF-optimized 256D",
            "cost_per_1k_tokens": "$0.00002",
            "speed_rank": "Fastest paid model",
            "index_info": index_info,
            "total_documents": len(self.metadata) if self.metadata else 0,
            "optimization": "IVF speed and accuracy optimized",
            "status": "Ready",
            "ivf_optimized": is_ivf,
            "expected_accuracy": "95-99%" if is_ivf else "100%",
            "expected_speed": "<30ms per query" if is_ivf else "varies"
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

    def optimize_ivf_parameters(self, target_accuracy: float = 0.95) -> Dict:
        """
        Optimize IVF parameters for specific accuracy targets.
        
        Args:
            target_accuracy: Target accuracy (0.95 = 95%, 0.99 = 99%)
            
        Returns:
            Dictionary with optimization results
        """
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        if not hasattr(self.indexer.index, 'nlist'):
            return {"error": "Not an IVF index"}
        
        optimization = self.indexer.optimize_ivf_parameters(target_accuracy=target_accuracy)
        return optimization

    def get_ivf_statistics(self) -> Dict:
        """Get detailed IVF index statistics."""
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        if not hasattr(self.indexer.index, 'nlist'):
            return {"error": "Not an IVF index"}
        
        return self.indexer.get_ivf_statistics()

    def compare_ivf_configurations(self, test_queries: List[str] = None, 
                                 nprobe_values: List[int] = None) -> Dict:
        """
        Compare different IVF configurations for speed vs accuracy.
        
        Args:
            test_queries: List of test queries (if None, uses default)
            nprobe_values: List of nprobe values to test
            
        Returns:
            Dictionary with comparison results
        """
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        if not hasattr(self.indexer.index, 'nlist'):
            return {"error": "Not an IVF index"}
        
        if test_queries is None:
            test_queries = [
                "What services does IndiVillage offer?",
                "Who is the CEO of the company?",
                "How can I contact IndiVillage?",
                "What makes IndiVillage unique?",
                "What industries does the company serve?"
            ]
        
        # Generate query embeddings
        query_embeddings = []
        for query in test_queries:
            embedding = self.embedder.get_embedding(query)
            query_embeddings.append(embedding)
        
        # Compare configurations
        comparison = self.indexer.compare_ivf_configurations(
            test_queries=query_embeddings,
            nprobe_values=nprobe_values
        )
        
        return comparison


def main():
    """Test the IVF-optimized OpenAI Small 256D document search system."""
    print(f"\n{'='*70}")
    print(f"🚀 TESTING IVF-OPTIMIZED OPENAI SMALL 256D SEARCH SYSTEM")
    print(f"{'='*70}")
    
    try:
        # Initialize search system
        search_system = OpenAISmall256DDocumentSearch()
        search_system.load_index()
        
        # Get system info
        info = search_system.get_system_info()
        print(f"\n📊 Ultra-Fast System Information:")
        print(f"   Model: {info['model']}")
        print(f"   Configuration: {info['configuration']}")
        print(f"   Dimensions: {info['dimensions']}")
        print(f"   Speed rank: {info['speed_rank']}")
        print(f"   Cost: {info['cost_per_1k_tokens']} per 1K tokens")
        print(f"   Total documents: {info['total_documents']}")
        print(f"   Index type: {info['index_info']['index_type']}")
        print(f"   Memory usage: {info['index_info']['memory_usage_mb']:.2f} MB")
        print(f"   Optimization: {info['optimization']}")
        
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
        
        # Dimension comparison
        print(f"\n🔍 Testing dimension comparison...")
        comparison = search_system.compare_with_other_dimensions()
        
        print(f"Current 256D performance:")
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

"""
OpenAI Small FAISS Document Search
Search interface for the small embedding model-powered FAISS index.
"""

import os
import sys
import time
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_embedder import OpenAISmallEmbedder
from faiss_indexer import FAISSHNSWIndexer

class SmallDocumentSearch:
    """Search interface for OpenAI small embedding-powered HNSW FAISS index."""
    
    def __init__(self, dimensions: int = 1024, M: int = 16, ef_construction: int = 200, ef_search: int = 50):
        self.dimensions = dimensions
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.embedder = None
        self.indexer = None
        self.metadata = None
        self.is_loaded = False
    
    def load_index(self):
        """Load the pre-built HNSW index and metadata."""
        if not os.path.exists('models/index.faiss'):
            raise FileNotFoundError("HNSW index not found. Please run 'python build_index.py' first.")
        
        if not os.path.exists('models/metadata.pkl'):
            raise FileNotFoundError("Metadata not found. Please run 'python build_index.py' first.")
        
        # Initialize embedder
        print(f"🔄 Loading OpenAI text-embedding-3-small ({self.dimensions}D)...")
        self.embedder = OpenAISmallEmbedder(dimensions=self.dimensions)
        
        # Initialize HNSW indexer
        self.indexer = FAISSHNSWIndexer(
            embedding_dim=self.dimensions,
            M=self.M,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search
        )
        
        # Load index and metadata
        self.metadata = self.indexer.load_index('models/index.faiss', 'models/metadata.pkl')
        
        self.is_loaded = True
        print("✅ OpenAI Small HNSW FAISS search system loaded and ready!")
        print("🚀 HNSW provides fast approximate nearest neighbor search")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for relevant documents."""
        if not self.is_loaded:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Generate query embedding
        query_embedding = self.embedder.get_embedding(query)
        
        # Normalize query embedding
        query_embedding = self.embedder.normalize_embeddings(query_embedding.reshape(1, -1))[0]
        
        # Search the index
        scores, indices = self.indexer.search(query_embedding, k)
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores, indices)):
            if idx < len(self.metadata):  # Valid index
                chunk = self.metadata[idx]
                results.append({
                    'rank': i + 1,
                    'score': float(score),
                    'text': chunk['text'],
                    'section': chunk['section'],
                    'document_type': chunk.get('document_type', 'unknown'),
                    'chunk_id': chunk.get('chunk_id', 0)
                })
        
        return results
    
    def search_with_timing(self, query: str, k: int = 5, ef_search: int = None) -> Dict:
        """Search with timing - from query to results using HNSW."""
        start_time = time.time()
        
        # Generate query embedding (includes API call time)
        query_embedding = self.embedder.get_embedding(query)
        
        # Normalize query embedding
        query_embedding = self.embedder.normalize_embeddings(query_embedding.reshape(1, -1))[0]
        
        # Search the HNSW index with optional ef_search override
        if ef_search is not None:
            scores, indices, search_time = self.indexer.search_with_timing(query_embedding, k, ef_search)
        else:
            scores, indices, search_time = self.indexer.search_with_timing(query_embedding, k)
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores, indices)):
            if idx < len(self.metadata):  # Valid index
                chunk = self.metadata[idx]
                results.append({
                    'rank': i + 1,
                    'score': float(score),
                    'text': chunk['text'],
                    'section': chunk['section'],
                    'document_type': chunk.get('document_type', 'unknown'),
                    'chunk_id': chunk.get('chunk_id', 0)
                })
        
        # Total time from query to results (including OpenAI API call)
        total_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        return {
            'query': query,
            'results': results,
            'search_time_ms': total_time,
            'hnsw_search_time_ms': search_time,
            'total_results': len(results),
            'model_info': {
                'model': 'text-embedding-3-small',
                'dimensions': self.dimensions,
                'cost_per_query': '$0.00002 per 1K tokens',
                'index_type': 'HNSW',
                'hnsw_ef_search': ef_search or self.ef_search
            }
        }

def main():
    """Test the HNSW document search system."""
    # Default to 1024D (the dimension we built the index with)
    # You can change this to match your built index dimensions
    test_dimensions = 1024
    
    print(f"\n{'='*70}")
    print(f"TESTING OPENAI SMALL HNSW FAISS SEARCH ({test_dimensions}D)")
    print(f"{'='*70}")
    
    try:
        search_system = SmallDocumentSearch(dimensions=test_dimensions)
        search_system.load_index()
        
        # Test searches
        queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO?",
            "What awards has the company won?",
            "How do I contact IndiVillage?",
            "What makes IndiVillage stand out?"
        ]
        
        print(f"\n🔍 Testing {len(queries)} queries...")
        print("-" * 50)
        
        total_time = 0
        for i, query in enumerate(queries, 1):
            print(f"\n{i}. Query: {query}")
            print("-" * 40)
            
            search_result = search_system.search_with_timing(query, k=3)
            total_time += search_result['search_time_ms']
            
            print(f"⚡ Total Time: {search_result['search_time_ms']:.2f} ms")
            print(f"🚀 HNSW Search Time: {search_result['hnsw_search_time_ms']:.2f} ms")
            print(f"🤖 Model: {search_result['model_info']['model']} ({test_dimensions}D)")
            print(f"🔧 Index: {search_result['model_info']['index_type']} (ef_search={search_result['model_info']['hnsw_ef_search']})")
            print(f"💰 Cost: {search_result['model_info']['cost_per_query']}")
            print(f"📊 Results: {search_result['total_results']}")
            
            for result in search_result['results']:
                doc_type = result.get('document_type', 'unknown')
                print(f"\n  Rank {result['rank']}: Score {result['score']:.4f}")
                print(f"  📄 Document Type: {doc_type.upper()}")
                print(f"  📁 Section: {result['section']}")
                print(f"  📝 Text: {result['text'][:200]}...")
        
        # Summary
        avg_time = total_time / len(queries)
        print(f"\n{'='*70}")
        print(f"📊 HNSW PERFORMANCE SUMMARY")
        print(f"{'='*70}")
        print(f"Total queries: {len(queries)}")
        print(f"Total time: {total_time:.2f} ms")
        print(f"Average time: {avg_time:.2f} ms")
        print(f"Model: text-embedding-3-small ({test_dimensions}D)")
        print(f"Index: HNSW (Hierarchical Navigable Small World)")
        print(f"Cost per query: ~$0.000002")
        print(f"🚀 HNSW provides excellent speed-accuracy tradeoff")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Please run 'python build_index.py --dimensions 1024' first.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

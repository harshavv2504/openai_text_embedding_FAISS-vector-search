"""
OpenAI Small FAISS IVF Document Search
Search interface for the small embedding model-powered FAISS IVF index.
Optimized for efficient approximate search on large document collections.
"""

import os
import sys
import time
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_embedder import OpenAISmallEmbedder
from faiss_indexer import FAISSIVFIndexer

class SmallDocumentSearch:
    """Search interface for OpenAI small embedding-powered FAISS IVF index."""
    
    def __init__(self, dimensions: int = 1024):
        self.dimensions = dimensions
        self.embedder = None
        self.indexer = None
        self.metadata = None
        self.is_loaded = False
    
    def load_index(self):
        """Load the pre-built index and metadata."""
        if not os.path.exists('models/index.faiss'):
            raise FileNotFoundError("Index not found. Please run 'python build_index.py' first.")
        
        if not os.path.exists('models/metadata.pkl'):
            raise FileNotFoundError("Metadata not found. Please run 'python build_index.py' first.")
        
        # Initialize embedder
        print(f"🔄 Loading OpenAI text-embedding-3-small ({self.dimensions}D)...")
        self.embedder = OpenAISmallEmbedder(dimensions=self.dimensions)
        
        # Initialize IVF indexer
        self.indexer = FAISSIVFIndexer(self.dimensions)
        
        # Load index and metadata
        self.metadata = self.indexer.load_index('models/index.faiss', 'models/metadata.pkl')
        
        self.is_loaded = True
        print("✅ OpenAI Small FAISS IVF search system loaded and ready!")
    
    def search(self, query: str, k: int = 5, nprobe: int = None) -> List[Dict]:
        """Search for relevant documents using IVF index."""
        if not self.is_loaded:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Generate query embedding
        query_embedding = self.embedder.get_embedding(query)
        
        # Normalize query embedding
        query_embedding = self.embedder.normalize_embeddings(query_embedding.reshape(1, -1))[0]
        
        # Search the IVF index
        scores, indices = self.indexer.search(query_embedding, k, nprobe=nprobe)
        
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
    
    def search_with_timing(self, query: str, k: int = 5, nprobe: int = None) -> Dict:
        """Search with timing - from query to results using IVF index."""
        start_time = time.time()
        
        # Generate query embedding (includes API call time)
        query_embedding = self.embedder.get_embedding(query)
        
        # Normalize query embedding
        query_embedding = self.embedder.normalize_embeddings(query_embedding.reshape(1, -1))[0]
        
        # Search the IVF index
        scores, indices = self.indexer.search(query_embedding, k, nprobe=nprobe)
        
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
            'total_results': len(results),
            'model_info': {
                'model': 'text-embedding-3-small',
                'dimensions': self.dimensions,
                'cost_per_query': '$0.00002 per 1K tokens',
                'index_type': 'IVF (Inverted File)',
                'nprobe_used': nprobe if nprobe else 'default'
            }
        }

def main():
    """Test the document search system."""
    # Default to 1024D (the dimension we built the index with)
    # You can change this to match your built index dimensions
    test_dimensions = 1024
    
    print(f"\n{'='*60}")
    print(f"TESTING OPENAI SMALL FAISS IVF SEARCH ({test_dimensions}D)")
    print(f"{'='*60}")
    print("🎯 Using IVF (Inverted File) index for efficient approximate search")
    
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
            
            print(f"⚡ Search Time: {search_result['search_time_ms']:.2f} ms")
            print(f"🤖 Model: {search_result['model_info']['model']} ({test_dimensions}D)")
            print(f"🔍 Index: {search_result['model_info']['index_type']}")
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
        print(f"\n{'='*60}")
        print(f"📊 PERFORMANCE SUMMARY")
        print(f"{'='*60}")
        print(f"Total queries: {len(queries)}")
        print(f"Total time: {total_time:.2f} ms")
        print(f"Average time: {avg_time:.2f} ms")
        print(f"Model: text-embedding-3-small ({test_dimensions}D)")
        print(f"Index: IVF (Inverted File) - optimized for large datasets")
        print(f"Cost per query: ~$0.000002")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Please run 'python build_index.py --dimensions 1024' first.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

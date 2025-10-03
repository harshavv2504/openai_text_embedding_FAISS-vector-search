#!/usr/bin/env python3
"""
Test script to verify HNSW implementation works correctly.
"""

import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_hnsw_indexer():
    """Test the HNSW indexer implementation."""
    try:
        from faiss_indexer import FAISSHNSWIndexer
        print("✅ HNSW Indexer imported successfully")
        
        # Test initialization
        indexer = FAISSHNSWIndexer(embedding_dim=1024, M=16, ef_construction=200, ef_search=50)
        print("✅ HNSW Indexer initialized successfully")
        
        # Test with dummy data
        dummy_embeddings = np.random.rand(10, 1024).astype(np.float32)
        dummy_metadata = [{'text': f'Test chunk {i}', 'section': 'Test', 'document_type': 'TEST'} for i in range(10)]
        
        # Test index building
        indexer.build_index(dummy_embeddings, dummy_metadata)
        print("✅ HNSW index built successfully")
        
        # Test search
        query = np.random.rand(1024).astype(np.float32)
        scores, indices = indexer.search(query, k=3)
        print(f"✅ HNSW search completed: {len(scores)} results")
        
        # Test index info
        info = indexer.get_index_info()
        print(f"✅ HNSW index info: {info['index_type']}")
        
        print("\n🎉 All HNSW tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ HNSW test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_imports():
    """Test all module imports."""
    try:
        from openai_small_embedder import OpenAISmallEmbedder
        print("✅ OpenAI Small Embedder imported successfully")
        
        from document_chunker import DocumentChunker
        print("✅ Document Chunker imported successfully")
        
        from faiss_indexer import FAISSHNSWIndexer
        print("✅ HNSW Indexer imported successfully")
        
        return True
    except Exception as e:
        print(f"❌ Import test failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing HNSW Implementation")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        sys.exit(1)
    
    # Test HNSW indexer
    if not test_hnsw_indexer():
        sys.exit(1)
    
    print("\n✅ All tests passed! HNSW implementation is working correctly.")

"""
Build FAISS Flat Index for OpenAI Small 256D Project
Creates and saves the ultra-fast FAISS flat index using OpenAI text-embedding-3-small with 256 dimensions.
Optimized for exact similarity search with maximum accuracy.
"""

import os
import sys
import time
import argparse
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_256d_embedder import OpenAISmall256DEmbedder
from document_chunker import DocumentChunker
from faiss_indexer import FAISSIndexer


def build_and_save_index(main_doc_path: str, faq_doc_path: str, 
                        force_rebuild: bool = False):
    """
    Build and save the ultra-fast FAISS flat index for OpenAI Small 256D embeddings.
    
    Args:
        main_doc_path: Path to the main document
        faq_doc_path: Path to the FAQ document
        force_rebuild: Whether to rebuild even if index exists
    """
    
    # Check if index already exists
    index_path = "models/index.faiss"
    metadata_path = "models/metadata.pkl"
    
    if os.path.exists(index_path) and os.path.exists(metadata_path) and not force_rebuild:
        print("✅ Index already exists. Use --force to rebuild.")
        return
    
    print(f"\n{'='*70}")
    print(f"🚀 BUILDING OPENAI SMALL 256D ULTRA-FAST FAISS FLAT INDEX")
    print(f"{'='*70}")
    print(f"📄 Main document: {main_doc_path}")
    print(f"❓ FAQ document: {faq_doc_path}")
    print(f"🔧 Index type: FLAT (exact search)")
    print(f"📊 Model: text-embedding-3-small (256D - ULTRA-FAST)")
    print(f"💰 Cost: $0.00002 per 1K tokens (5x cheaper than ada-002)")
    print(f"🎯 Accuracy: 100% (exact similarity matching)")
    
    start_time = time.time()
    
    # Step 1: Initialize components
    print(f"\n🔄 Step 1: Initializing ultra-fast components...")
    try:
        embedder = OpenAISmall256DEmbedder()
        
        # Test API connection first
        if not embedder.test_api_connection():
            print("❌ Cannot proceed without OpenAI API connection")
            return
            
    except Exception as e:
        print(f"❌ Failed to initialize embedder: {e}")
        print("Please check your OpenAI API key in .env file")
        return
    
    chunker = DocumentChunker()  # Optimized for 256D
    indexer = FAISSIndexer(embedding_dim=256)
    
    # Step 2: Chunk documents (optimized for 256D)
    print(f"\n🔄 Step 2: Chunking documents (256D optimized)...")
    
    # Chunk main document
    print(f"📄 Processing main document...")
    main_chunks = chunker.chunk_main_document(main_doc_path)
    
    # Chunk FAQ document
    print(f"❓ Processing FAQ document...")
    faq_chunks = chunker.chunk_faq_document(faq_doc_path)
    
    # Combine and optimize for 256D
    all_chunks = main_chunks + faq_chunks
    optimized_chunks = chunker.optimize_for_256d(all_chunks)
    
    if not optimized_chunks:
        print("❌ No chunks found. Please check your input files.")
        return
    
    print(f"✅ Total optimized chunks: {len(optimized_chunks)}")
    print(f"   📄 Main document: {len(main_chunks)} chunks")
    print(f"   ❓ FAQ document: {len(faq_chunks)} chunks")
    print(f"   🎯 256D optimized: {len(optimized_chunks)} final chunks")
    
    # Get chunking statistics
    stats = chunker.get_chunk_statistics(optimized_chunks)
    print(f"\n📊 256D Optimized Chunking Statistics:")
    print(f"   Average length: {stats['avg_length']:.1f} characters")
    print(f"   Min/Max length: {stats['min_length']}/{stats['max_length']} characters")
    print(f"   Optimization: {stats['optimization']}")
    
    # Step 3: Generate ultra-fast 256D embeddings
    print(f"\n🔄 Step 3: Generating ultra-fast 256D embeddings...")
    
    # Extract texts for embedding
    texts = [chunk['text'] for chunk in optimized_chunks]
    
    # Generate embeddings with OpenAI Small 256D
    try:
        embeddings = embedder.get_embeddings_batch(texts, batch_size=100)
    except Exception as e:
        print(f"❌ Failed to generate embeddings: {e}")
        return
    
    print(f"✅ Generated {len(embeddings)} ultra-fast 256D embeddings")
    print(f"📊 Embedding shape: {embeddings.shape}")
    
    # Step 4: Build optimized FAISS flat index
    print(f"\n🔄 Step 4: Building FLAT FAISS index (256D optimized)...")
    
    # Prepare metadata
    metadata = []
    for chunk in optimized_chunks:
        metadata.append({
            'text': chunk['text'],
            'section': chunk['section'],
            'document_type': chunk['document_type']
        })
    
    # Build the flat index
    index = indexer.build_flat_index(embeddings, metadata)
    
    # Optimize for ultra-fast performance
    optimization = indexer.optimize_for_speed()
    print(f"🎯 Speed optimization: {optimization.get('optimization', 'Applied')}")
    
    # Step 5: Save index and metadata
    print(f"\n🔄 Step 5: Saving ultra-fast index and metadata...")
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    # Save the index
    indexer.save_index(index_path, metadata_path)
    
    # Calculate total time
    total_time = time.time() - start_time
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"✅ OPENAI SMALL 256D ULTRA-FAST FLAT INDEX BUILD COMPLETE!")
    print(f"{'='*70}")
    print(f"📊 Total chunks: {len(optimized_chunks)}")
    print(f"🚀 Model: text-embedding-3-small (256D - ULTRA-FAST)")
    print(f"💰 Cost optimization: 5x cheaper than ada-002")
    print(f"🔧 Index type: FLAT (exact search)")
    print(f"🎯 Accuracy: 100% (exact similarity matching)")
    print(f"⚡ Build time: {total_time:.2f} seconds")
    print(f"💾 Index saved: {index_path}")
    print(f"📋 Metadata saved: {metadata_path}")
    
    # Get index info
    info = indexer.get_index_info()
    print(f"📈 Memory usage: ~{info['memory_usage_mb']:.2f} MB")
    print(f"🎯 Optimization: {info['optimization']}")
    
    # Performance preview
    print(f"\n🚀 PERFORMANCE PREVIEW:")
    print(f"   Expected search speed: <50ms per query")
    print(f"   Throughput: >20 queries/second")
    print(f"   Memory efficient: 256D vectors")
    print(f"   Cost effective: Ultra-low API costs")
    print(f"   Accuracy: 100% (exact similarity matching)")
    
    print(f"\n🎯 Ready for ultra-fast searches!")
    print(f"   Run: python document_search.py")
    print(f"   Run: python chatbot.py")


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(description="Build ultra-fast FAISS flat index for OpenAI Small 256D embeddings")
    parser.add_argument("--force", action="store_true", 
                       help="Force rebuild even if index exists")
    parser.add_argument("--main-doc", default="data/IndiVillage_Tech_Solutions_Overview.txt",
                       help="Path to main document")
    parser.add_argument("--faq-doc", default="data/faq.txt",
                       help="Path to FAQ document")
    
    args = parser.parse_args()
    
    # Check if input files exist
    if not os.path.exists(args.main_doc):
        print(f"❌ Main document not found: {args.main_doc}")
        return
    
    if not os.path.exists(args.faq_doc):
        print(f"❌ FAQ document not found: {args.faq_doc}")
        return
    
    # Check for .env file
    if not os.path.exists('.env'):
        print(f"⚠️  No .env file found. Please create one with your OPENAI_API_KEY")
        print(f"   Example: echo OPENAI_API_KEY=your_key_here > .env")
    
    # Build the flat index
    try:
        build_and_save_index(
            main_doc_path=args.main_doc,
            faq_doc_path=args.faq_doc,
            force_rebuild=args.force
        )
    except KeyboardInterrupt:
        print(f"\n⚠️ Build interrupted by user")
    except Exception as e:
        print(f"\n❌ Error building index: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

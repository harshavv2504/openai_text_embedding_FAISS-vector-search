"""
Build FAISS Index for OpenAI Small Embeddings
Creates and saves a searchable index using text-embedding-3-small.
"""

import os
import sys
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_embedder import OpenAISmallEmbedder
from document_chunker import DocumentChunker
from faiss_indexer import FAISSHNSWIndexer

def build_and_save_index(
    main_doc_path: str = "data/IndiVillage_Tech_Solutions_Overview.txt",
    faq_doc_path: str = "data/faq.txt",
    dimensions: int = 1024,
    index_type: str = "hnsw",
    M: int = 16,
    ef_construction: int = 200,
    ef_search: int = 50
) -> None:
    """
    Build and save optimized HNSW FAISS index with OpenAI small embeddings.
    
    Args:
        main_doc_path: Path to main document
        faq_doc_path: Path to FAQ document
        dimensions: Embedding dimensions (256, 512, 1024, or 1536)
        index_type: FAISS index type (only "hnsw" supported)
        M: Number of bi-directional links per node (default: 16)
        ef_construction: Construction parameter for HNSW (default: 200)
        ef_search: Search parameter for HNSW (default: 50)
    """
    print("🚀 Building Optimized HNSW FAISS Index with OpenAI text-embedding-3-small")
    print("=" * 70)
    
    # Initialize components
    print(f"🔧 Initializing HNSW components with {dimensions}D embeddings...")
    embedder = OpenAISmallEmbedder(dimensions=dimensions)
    chunker = DocumentChunker()
    indexer = FAISSHNSWIndexer(
        embedding_dim=dimensions,
        M=M,
        ef_construction=ef_construction,
        ef_search=ef_search
    )
    
    # Process documents
    print("\n📄 Processing documents...")
    
    # Chunk main document
    if os.path.exists(main_doc_path):
        main_chunks = chunker.chunk_main_document(main_doc_path)
    else:
        print(f"⚠️ Main document not found: {main_doc_path}")
        main_chunks = []
    
    # Chunk FAQ document
    if os.path.exists(faq_doc_path):
        faq_chunks = chunker.chunk_faq_document(faq_doc_path)
    else:
        print(f"⚠️ FAQ document not found: {faq_doc_path}")
        faq_chunks = []
    
    # Combine all chunks
    all_chunks = main_chunks + faq_chunks
    
    if not all_chunks:
        raise ValueError("No chunks found. Please check your document paths.")
    
    print(f"📊 Total chunks: {len(all_chunks)}")
    print(f"   - Main document: {len(main_chunks)} chunks")
    print(f"   - FAQ document: {len(faq_chunks)} chunks")
    
    # Get chunk statistics
    stats = chunker.get_chunk_stats(all_chunks)
    print(f"\n📈 Chunk Statistics:")
    print(f"   - Average length: {stats['avg_char_length']:.0f} characters")
    print(f"   - Average words: {stats['avg_word_count']:.0f} words")
    print(f"   - Document types: {', '.join(stats['document_types'])}")
    
    # Generate embeddings
    print(f"\n🔄 Generating {dimensions}D embeddings...")
    texts = [chunk['text'] for chunk in all_chunks]
    embeddings = embedder.get_embeddings_batch(texts, batch_size=50)
    
    # Normalize embeddings for better similarity search
    embeddings = embedder.normalize_embeddings(embeddings)
    print("✅ Embeddings normalized for optimal similarity search")
    
    # Build HNSW index
    print(f"\n🏗️ Building optimized HNSW index...")
    indexer.build_index(embeddings, all_chunks, index_type=index_type)
    
    # Save index
    print("\n💾 Saving HNSW index and metadata...")
    indexer.save_index('models/index.faiss', 'models/metadata.pkl')
    
    # Display index info
    info = indexer.get_index_info()
    print(f"\n📊 HNSW Index Information:")
    for key, value in info.items():
        print(f"   - {key}: {value}")
    
    print(f"\n✅ HNSW index building complete!")
    print(f"🎯 Ready for fast approximate search with {dimensions}D embeddings")
    print(f"💰 Model: text-embedding-3-small (cost-optimized)")
    print(f"🚀 HNSW provides excellent speed-accuracy tradeoff")

def main():
    """Main function with HNSW-specific configuration options."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Build optimized HNSW FAISS index with OpenAI small embeddings')
    parser.add_argument('--dimensions', type=int, choices=[256, 512, 1024, 1536], 
                       default=1024, help='Embedding dimensions (default: 1024)')
    parser.add_argument('--index-type', choices=['hnsw'], 
                       default='hnsw', help='FAISS index type (only HNSW supported)')
    parser.add_argument('--main-doc', default='data/IndiVillage_Tech_Solutions_Overview.txt',
                       help='Path to main document')
    parser.add_argument('--faq-doc', default='data/faq.txt',
                       help='Path to FAQ document')
    parser.add_argument('--M', type=int, default=16,
                       help='HNSW M parameter: number of bi-directional links per node (default: 16)')
    parser.add_argument('--ef-construction', type=int, default=200,
                       help='HNSW ef_construction parameter (default: 200)')
    parser.add_argument('--ef-search', type=int, default=50,
                       help='HNSW ef_search parameter (default: 50)')
    
    args = parser.parse_args()
    
    try:
        build_and_save_index(
            main_doc_path=args.main_doc,
            faq_doc_path=args.faq_doc,
            dimensions=args.dimensions,
            index_type=args.index_type,
            M=args.M,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search
        )
    except Exception as e:
        print(f"❌ Error building HNSW index: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

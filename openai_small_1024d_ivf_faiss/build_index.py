"""
Build FAISS IVF Index for OpenAI Small Embeddings
Creates and saves an optimized IVF (Inverted File) index using text-embedding-3-small.
Specialized for efficient approximate search on large document collections.
"""

import os
import sys
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_embedder import OpenAISmallEmbedder
from document_chunker import DocumentChunker
from faiss_indexer import FAISSIVFIndexer

def build_and_save_index(
    main_doc_path: str = "data/IndiVillage_Tech_Solutions_Overview.txt",
    faq_doc_path: str = "data/faq.txt",
    dimensions: int = 1024,
    nlist: int = None
) -> None:
    """
    Build and save FAISS IVF index with OpenAI small embeddings.
    
    Args:
        main_doc_path: Path to main document
        faq_doc_path: Path to FAQ document
        dimensions: Embedding dimensions (256, 512, 1024, or 1536)
        nlist: Number of clusters for IVF (auto-calculated if None)
    """
    print("🚀 Building FAISS IVF Index with OpenAI text-embedding-3-small")
    print("=" * 60)
    print("🎯 Optimized for efficient approximate search on large datasets")
    
    # Initialize components
    print(f"🔧 Initializing components with {dimensions}D embeddings...")
    embedder = OpenAISmallEmbedder(dimensions=dimensions)
    chunker = DocumentChunker()
    indexer = FAISSIVFIndexer(embedding_dim=dimensions, nlist=nlist)
    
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
    
    # Build IVF index
    print(f"\n🏗️ Building IVF index...")
    indexer.build_index(embeddings, all_chunks)
    
    # Save index
    print("\n💾 Saving IVF index and metadata...")
    indexer.save_index('models/index.faiss', 'models/metadata.pkl')
    
    # Display index info
    info = indexer.get_index_info()
    print(f"\n📊 IVF Index Information:")
    for key, value in info.items():
        print(f"   - {key}: {value}")
    
    print(f"\n✅ IVF index building complete!")
    print(f"🎯 Ready for efficient approximate search with {dimensions}D embeddings")
    print(f"💰 Model: text-embedding-3-small (cost-optimized)")
    print(f"🔍 IVF clustering optimized for your dataset size")

def main():
    """Main function with configuration options."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Build FAISS IVF index with OpenAI small embeddings')
    parser.add_argument('--dimensions', type=int, choices=[256, 512, 1024, 1536], 
                       default=1024, help='Embedding dimensions (default: 1024)')
    parser.add_argument('--nlist', type=int, default=None,
                       help='Number of clusters for IVF (auto-calculated if not specified)')
    parser.add_argument('--main-doc', default='data/IndiVillage_Tech_Solutions_Overview.txt',
                       help='Path to main document')
    parser.add_argument('--faq-doc', default='data/faq.txt',
                       help='Path to FAQ document')
    
    args = parser.parse_args()
    
    try:
        build_and_save_index(
            main_doc_path=args.main_doc,
            faq_doc_path=args.faq_doc,
            dimensions=args.dimensions,
            nlist=args.nlist
        )
    except Exception as e:
        print(f"❌ Error building IVF index: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

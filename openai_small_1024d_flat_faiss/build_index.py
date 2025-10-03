"""
Build FAISS Flat Index for OpenAI Small 1024D Embeddings
Creates and saves a searchable flat index using text-embedding-3-small with 1024 dimensions.
Optimized for exact similarity search with high accuracy.
"""

import os
import sys
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_embedder import OpenAISmallEmbedder
from document_chunker import DocumentChunker
from faiss_indexer import FAISSIndexer

def build_and_save_index(
    main_doc_path: str = "data/IndiVillage_Tech_Solutions_Overview.txt",
    faq_doc_path: str = "data/faq.txt"
) -> None:
    """
    Build and save FAISS flat index with OpenAI small 1024D embeddings.
    
    Args:
        main_doc_path: Path to main document
        faq_doc_path: Path to FAQ document
    """
    print("🚀 Building FAISS Flat Index with OpenAI text-embedding-3-small (1024D)")
    print("=" * 60)
    print("🎯 Using exact similarity search for maximum accuracy")
    
    # Initialize components
    dimensions = 1024  # Fixed to 1024D for this implementation
    print(f"🔧 Initializing components with {dimensions}D embeddings...")
    embedder = OpenAISmallEmbedder(dimensions=dimensions)
    chunker = DocumentChunker()
    indexer = FAISSIndexer(embedding_dim=dimensions)
    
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
    
    # Build flat index
    print(f"\n🏗️ Building FLAT index...")
    indexer.build_flat_index(embeddings, all_chunks)
    
    # Save index
    print("\n💾 Saving index and metadata...")
    indexer.save_index('models/index.faiss', 'models/metadata.pkl')
    
    # Display index info
    info = indexer.get_index_info()
    print(f"\n📊 Index Information:")
    for key, value in info.items():
        print(f"   - {key}: {value}")
    
    print(f"\n✅ Flat index building complete!")
    print(f"🎯 Ready for exact search with {dimensions}D embeddings")
    print(f"💰 Model: text-embedding-3-small (cost-optimized)")
    print(f"🔍 Index type: FLAT (exact similarity search)")
    print(f"📈 Accuracy: 100% (exact results)")

def main():
    """Main function with configuration options."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Build FAISS flat index with OpenAI small 1024D embeddings')
    parser.add_argument('--main-doc', default='data/IndiVillage_Tech_Solutions_Overview.txt',
                       help='Path to main document')
    parser.add_argument('--faq-doc', default='data/faq.txt',
                       help='Path to FAQ document')
    
    args = parser.parse_args()
    
    try:
        build_and_save_index(
            main_doc_path=args.main_doc,
            faq_doc_path=args.faq_doc
        )
    except Exception as e:
        print(f"❌ Error building index: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

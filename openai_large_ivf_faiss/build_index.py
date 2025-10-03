"""
OpenAI FAISS IVF Index Builder
Builds and saves the FAISS IVF index using OpenAI text-embedding-3-large model.
Optimized for efficient approximate similarity search with clustering-based indexing.
"""

import os
import sys
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_embedder import OpenAIEmbedder
from document_chunker import DocumentChunker
from faiss_indexer import FAISSIndexer

class OpenAIIndexBuilder:
    """Builds FAISS IVF index using OpenAI embeddings."""
    
    def __init__(self, model_name: str = "text-embedding-3-large"):
        self.embedder = OpenAIEmbedder(model_name)
        self.chunker = DocumentChunker()
        self.indexer = FAISSIndexer(self.embedder.get_embedding_dimensions())
        print(f"✅ OpenAI FAISS IVF Index Builder initialized with {model_name}")
    
    def build_index(self, main_doc_path: str, faq_doc_path: str):
        """Build the complete IVF index from both documents."""
        print("🚀 Starting OpenAI FAISS IVF Index Building...")
        print("=" * 60)
        print("🎯 Using clustering-based approximate search for efficiency")
        
        all_chunks = []
        
        # Process main document
        print("📄 Processing main document...")
        with open(main_doc_path, 'r', encoding='utf-8') as f:
            main_text = f.read()
        
        main_chunks = self.chunker.chunk_main_document(main_text)
        all_chunks.extend(main_chunks)
        print(f"✅ Created {len(main_chunks)} chunks from main document")
        
        # Process FAQ document
        print("❓ Processing FAQ document...")
        with open(faq_doc_path, 'r', encoding='utf-8') as f:
            faq_text = f.read()
        
        faq_chunks = self.chunker.chunk_faq_document(faq_text)
        all_chunks.extend(faq_chunks)
        print(f"✅ Created {len(faq_chunks)} chunks from FAQ document")
        
        print(f"📊 Total chunks: {len(all_chunks)}")
        
        # Extract texts for embedding
        texts = [chunk['text'] for chunk in all_chunks]
        
        # Generate embeddings
        print("🧠 Generating OpenAI embeddings...")
        embeddings = self.embedder.get_embeddings_batch(texts, batch_size=50)
        
        # Create and populate FAISS IVF index
        print("🔍 Creating FAISS IVF index...")
        self.indexer.create_ivf_index()
        self.indexer.add_embeddings(embeddings, all_chunks)
        
        # Save index and metadata
        print("💾 Saving index and metadata...")
        self.indexer.save_index(
            'models/index.faiss',
            'models/metadata.pkl',
            all_chunks
        )
        
        print("=" * 60)
        print("✅ OpenAI FAISS IVF Index Building Completed!")
        print(f"📊 Index contains {len(all_chunks)} chunks")
        print(f"🧠 Using {self.embedder.model_name} ({self.embedder.get_embedding_dimensions()} dimensions)")
        print(f"🔍 Index type: IVF (clustering-based approximate search)")
        print(f"⚡ Efficiency: Optimized for large datasets with clustering")
        
        return all_chunks

def main():
    """Main function to build the index."""
    # Check if API key is set
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ Error: OPENAI_API_KEY environment variable not set.")
        print("Please set your OpenAI API key:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        return
    
    # Build IVF index
    builder = OpenAIIndexBuilder()
    builder.build_index(
        'data/IndiVillage_Tech_Solutions_Overview.txt',
        'data/faq.txt'
    )

if __name__ == "__main__":
    main()

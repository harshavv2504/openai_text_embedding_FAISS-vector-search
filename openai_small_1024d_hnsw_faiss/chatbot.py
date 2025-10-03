"""
OpenAI Small FAISS Interactive Chatbot
Interactive chatbot interface for small embedding-powered document search.
"""

import os
import sys
from typing import Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from document_search import SmallDocumentSearch

class SmallChatbot:
    """Interactive chatbot for OpenAI Small HNSW FAISS search."""
    
    def __init__(self, dimensions: int = 1024, M: int = 16, ef_construction: int = 200, ef_search: int = 50):
        self.search_system = SmallDocumentSearch(
            dimensions=dimensions,
            M=M,
            ef_construction=ef_construction,
            ef_search=ef_search
        )
        self.dimensions = dimensions
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.is_ready = False
    
    def initialize(self) -> bool:
        """Initialize the chatbot by loading the HNSW index."""
        try:
            self.search_system.load_index()
            self.is_ready = True
            print(f"🚀 OpenAI Small HNSW FAISS Chatbot ready! ({self.dimensions}D embeddings)")
            print("💰 Cost-optimized with text-embedding-3-small")
            print(f"🔧 HNSW Config: M={self.M}, ef_search={self.ef_search}")
            return True
        except Exception as e:
            print(f"❌ Failed to initialize HNSW chatbot: {e}")
            return False
    
    def search(self, query: str) -> Dict:
        """Search for relevant content."""
        if not self.is_ready:
            return {"error": "Chatbot not initialized"}
        
        return self.search_system.search_with_timing(query, k=3)
    
    def format_response(self, search_result: Dict) -> str:
        """Format search results for display."""
        if 'error' in search_result:
            return f"❌ {search_result['error']}"
        
        model_info = search_result.get('model_info', {})
        response = f"🔍 **Query:** {search_result['query']}\n"
        response += f"⚡ **Total Time:** {search_result['search_time_ms']:.2f} ms\n"
        response += f"🚀 **HNSW Search Time:** {search_result.get('hnsw_search_time_ms', 0):.2f} ms\n"
        response += f"🤖 **Model:** {model_info.get('model', 'Unknown')} ({self.dimensions}D)\n"
        response += f"🔧 **Index:** {model_info.get('index_type', 'Unknown')} (ef_search={model_info.get('hnsw_ef_search', 'Unknown')})\n"
        response += f"💰 **Cost:** {model_info.get('cost_per_query', 'Unknown')}\n"
        response += f"📊 **Found:** {search_result['total_results']} results\n\n"
        
        for result in search_result['results']:
            doc_type = result.get('document_type', 'unknown')
            response += f"**{result['rank']}. Score: {result['score']:.4f}**\n"
            response += f"📄 Document Type: {doc_type.upper()}\n"
            response += f"📁 Section: {result['section']}\n"
            response += f"📝 Full Content:\n{result['text']}\n"
            response += "=" * 80 + "\n\n"
        
        return response
    
    def run(self):
        """Run the interactive chatbot."""
        if not self.initialize():
            return
        
        print("\n" + "=" * 70)
        print("🤖 OPENAI SMALL HNSW FAISS CHATBOT")
        print("=" * 70)
        print("Type 'help' for commands or 'quit' to exit.")
        print("Ask me anything about IndiVillage!")
        print("🚀 Powered by HNSW for fast approximate search")
        print("=" * 70)
        
        while True:
            try:
                query = input("\n❓ Your question: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 Exiting chatbot. Goodbye!")
                    break
                
                if query.lower() == 'help':
                    self.show_help()
                    continue
                
                if query.lower() == 'info':
                    self.show_model_info()
                    continue
                
                print("\n🔍 Searching...")
                search_result = self.search(query)
                response = self.format_response(search_result)
                print(response)
                
            except KeyboardInterrupt:
                print("\n👋 Exiting chatbot. Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def show_help(self):
        """Show help information."""
        help_text = """
🆘 **HNSW CHATBOT COMMANDS:**
- Type any question to search the documents
- 'help' - Show this help message
- 'info' - Show model information
- 'quit' or 'exit' - Exit the chatbot

💡 **TIPS:**
- Ask specific questions for better results
- Try different phrasings if you don't find what you need
- The system searches both main document and FAQ sections

🤖 **MODEL INFO:**
- Using OpenAI text-embedding-3-small
- Dimensions: {dimensions}D
- Index: HNSW (Hierarchical Navigable Small World)
- HNSW Config: M={M}, ef_search={ef_search}
- Cost: $0.00002 per 1K tokens (5x cheaper than ada-002)
- Performance: Excellent balance of speed, quality, and cost
- Search: Fast approximate nearest neighbor search
        """.format(
            dimensions=self.dimensions,
            M=self.M,
            ef_search=self.ef_search
        )
        print(help_text)
    
    def show_model_info(self):
        """Show detailed model information."""
        if self.search_system.embedder:
            info = self.search_system.embedder.get_model_info()
            print(f"\n🤖 **MODEL INFORMATION:**")
            print(f"Model: {info['model_name']}")
            print(f"Dimensions: {info['dimensions']}")
            print(f"Max Tokens: {info['max_tokens']:,}")
            print(f"Cost per 1K tokens: ${info['cost_per_1k_tokens']}")
            print(f"MIRACL Score: {info['performance']['MIRACL']}")
            print(f"MTEB Score: {info['performance']['MTEB']}")
            print(f"\n✨ **ADVANTAGES:**")
            for advantage in info['advantages']:
                print(f"  • {advantage}")

def main():
    """Main function with HNSW configuration options."""
    import argparse
    
    parser = argparse.ArgumentParser(description='OpenAI Small HNSW FAISS Chatbot')
    parser.add_argument('--dimensions', type=int, choices=[256, 512, 1024, 1536], 
                       default=1024, help='Embedding dimensions (default: 1024)')
    parser.add_argument('--M', type=int, default=16,
                       help='HNSW M parameter: number of bi-directional links per node (default: 16)')
    parser.add_argument('--ef-construction', type=int, default=200,
                       help='HNSW ef_construction parameter (default: 200)')
    parser.add_argument('--ef-search', type=int, default=50,
                       help='HNSW ef_search parameter (default: 50)')
    
    args = parser.parse_args()
    
    chatbot = SmallChatbot(
        dimensions=args.dimensions,
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search
    )
    chatbot.run()

if __name__ == "__main__":
    main()

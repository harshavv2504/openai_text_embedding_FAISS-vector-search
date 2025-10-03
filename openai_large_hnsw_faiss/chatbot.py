"""
OpenAI FAISS Interactive Chatbot
Interactive chatbot interface for OpenAI-powered document search.
"""

import os
import sys
import time
from typing import Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from document_search import OpenAIDocumentSearch

class OpenAIChatbot:
    """Interactive chatbot for OpenAI FAISS search."""
    
    def __init__(self, model_name: str = "text-embedding-3-large"):
        self.search_system = OpenAIDocumentSearch(model_name)
        self.is_ready = False
    
    def initialize(self) -> bool:
        """Initialize the chatbot by loading the index."""
        try:
            self.search_system.load_index()
            self.is_ready = True
            print("🚀 OpenAI FAISS Chatbot ready! Ask me anything about IndiVillage.")
            return True
        except Exception as e:
            print(f"❌ Failed to initialize chatbot: {e}")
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
        
        response = f"🔍 **Query:** {search_result['query']}\n"
        response += f"⚡ **Search Time:** {search_result['search_time_ms']:.2f} ms\n"
        response += f"📊 **Found:** {search_result['total_results']} results\n\n"
        
        for result in search_result['results']:
            doc_type = result.get('document_type', 'unknown')
            response += f"**{result['rank']}. Score: {result['score']:.4f}**\n"
            response += f"📄 Document Type: {doc_type.upper()}\n"
            response += f"📁 Section: {result['section']}\n"
            response += f"📝 Full Content:\n{result['text']}\n"
            response += "=" * 80 + "\n\n"
        
        return response

def main():
    """Run the interactive chatbot."""
    chatbot = OpenAIChatbot()
    
    # Initialize
    if not chatbot.initialize():
        return
    
    print("\n" + "="*60)
    print("🤖 OPENAI FAISS CHATBOT")
    print("="*60)
    print("Type 'help' for commands or 'quit' to exit.")
    print("Ask me anything about IndiVillage!")
    print("="*60)
    
    while True:
        try:
            query = input("\n❓ Your question: ").strip()
            
            if query.lower() == 'quit':
                print("👋 Exiting chatbot. Goodbye!")
                break
            elif query.lower() == 'help':
                print("\n--- Chatbot Help ---")
                print("You can ask questions about IndiVillage.")
                print("Example questions:")
                print("  - What services does IndiVillage offer?")
                print("  - Who is the CEO?")
                print("  - What awards has the company won?")
                print("  - How do I contact IndiVillage?")
                print("  - What makes IndiVillage stand out?")
                print("Type 'quit' to exit the chatbot.")
                print("--------------------")
            elif not query:
                print("Please enter a question.")
            else:
                print("\n🔍 Searching...")
                search_result = chatbot.search(query)
                response = chatbot.format_response(search_result)
                print(response)
                
        except KeyboardInterrupt:
            print("\n👋 Exiting chatbot. Goodbye!")
            break
        except Exception as e:
            print(f"❌ An error occurred: {e}")

if __name__ == "__main__":
    main()

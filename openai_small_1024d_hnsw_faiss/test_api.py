"""
Test OpenAI API Connection
Quick test to verify the updated API is working correctly.
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_embedder import OpenAISmallEmbedder

def test_api_connection():
    """Test the OpenAI API connection and embedding generation."""
    print("🧪 Testing OpenAI API Connection")
    print("=" * 40)
    
    # Check if API key is set
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ OPENAI_API_KEY not found in environment variables")
        print("📝 Please create a .env file with your API key:")
        print("   OPENAI_API_KEY=your_actual_api_key_here")
        return False
    
    print(f"✅ API key found: {api_key[:8]}...{api_key[-4:]}")
    
    # Test different dimension configurations
    test_dimensions = [256, 512, 1024, 1536]
    test_text = "This is a test sentence for embedding generation."
    
    for dimensions in test_dimensions:
        print(f"\n🔧 Testing {dimensions}D embeddings...")
        
        try:
            # Initialize embedder
            embedder = OpenAISmallEmbedder(dimensions=dimensions)
            
            # Generate test embedding
            print("🔄 Generating test embedding...")
            embedding = embedder.get_embedding(test_text)
            
            print(f"✅ Success! Generated {len(embedding)}D embedding")
            print(f"📊 Embedding shape: {embedding.shape}")
            print(f"📈 Sample values: {embedding[:5]}")
            
            # Test model info
            info = embedder.get_model_info()
            print(f"🤖 Model: {info['model_name']}")
            print(f"💰 Cost per 1K tokens: ${info['cost_per_1k_tokens']}")
            
        except Exception as e:
            print(f"❌ Error with {dimensions}D: {e}")
            return False
    
    print(f"\n🎉 All tests passed! OpenAI API is working correctly.")
    return True

if __name__ == "__main__":
    success = test_api_connection()
    if not success:
        sys.exit(1)

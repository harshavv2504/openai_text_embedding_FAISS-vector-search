"""
Test OpenAI API Connection for Ultra-Fast 256D Embeddings
Verify API connectivity and test ultra-fast performance.
"""

import os
import sys
import time
from dotenv import load_dotenv

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from openai_small_256d_embedder import OpenAISmall256DEmbedder

# Load environment variables
load_dotenv()


def test_api_connection():
    """Test OpenAI API connection and ultra-fast 256D performance."""
    print(f"\n{'='*60}")
    print(f"🧪 TESTING OPENAI API CONNECTION (Ultra-Fast 256D)")
    print(f"{'='*60}")
    
    # Check for API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ OPENAI_API_KEY not found in environment variables.")
        print("💡 Please create a .env file with your API key:")
        print("   echo OPENAI_API_KEY=your_key_here > .env")
        return False
    
    print(f"✅ API key found: {api_key[:8]}...{api_key[-4:]}")
    
    try:
        # Initialize ultra-fast embedder
        print(f"\n🔄 Initializing ultra-fast 256D embedder...")
        embedder = OpenAISmall256DEmbedder()
        
        # Test basic connection
        print(f"\n🔄 Testing basic API connection...")
        if not embedder.test_api_connection():
            return False
        
        # Test ultra-fast single embedding
        print(f"\n🔄 Testing ultra-fast single embedding...")
        test_text = "IndiVillage provides comprehensive technology solutions for businesses worldwide."
        
        start_time = time.time()
        embedding = embedder.get_embedding(test_text)
        end_time = time.time()
        
        latency_ms = (end_time - start_time) * 1000
        
        print(f"✅ Ultra-fast embedding generated successfully!")
        print(f"📊 Embedding dimensions: {len(embedding)}")
        print(f"⚡ Latency: {latency_ms:.2f} ms")
        print(f"🎯 Configuration: 256D (ultra-fast)")
        print(f"📈 First 5 dimensions: {embedding[:5]}")
        
        # Test batch processing
        print(f"\n🔄 Testing ultra-fast batch processing...")
        test_texts = [
            "What services does IndiVillage offer?",
            "Who is the CEO of the company?",
            "How can I contact IndiVillage?",
            "What makes IndiVillage unique?",
            "What industries does the company serve?"
        ]
        
        start_time = time.time()
        batch_embeddings = embedder.get_embeddings_batch(test_texts, batch_size=5)
        end_time = time.time()
        
        batch_time = end_time - start_time
        texts_per_second = len(test_texts) / batch_time
        
        print(f"✅ Ultra-fast batch processing completed!")
        print(f"📊 Batch shape: {batch_embeddings.shape}")
        print(f"⚡ Batch time: {batch_time:.2f} seconds")
        print(f"🚀 Speed: {texts_per_second:.2f} texts/second")
        
        # Test dimension comparison
        print(f"\n🔄 Testing dimension comparison...")
        comparison = embedder.compare_dimensions("Test query for dimension comparison")
        
        print(f"✅ Dimension comparison completed!")
        print(f"📊 Available dimensions: {list(comparison.keys())}")
        
        # Performance benchmark
        print(f"\n🔄 Running ultra-fast performance benchmark...")
        benchmark = embedder.benchmark_speed(num_texts=20, text_lengths=[100, 300])
        
        print(f"✅ Performance benchmark completed!")
        
        # Final summary
        print(f"\n{'='*60}")
        print(f"✅ ULTRA-FAST 256D API TEST SUCCESSFUL!")
        print(f"{'='*60}")
        print(f"🎯 Configuration: text-embedding-3-small (256D)")
        print(f"⚡ Single embedding: {latency_ms:.2f} ms")
        print(f"🚀 Batch processing: {texts_per_second:.2f} texts/sec")
        print(f"💰 Cost per 1K tokens: $0.00002 (5x cheaper than ada-002)")
        print(f"🏆 Performance rank: #1 Fastest paid embedding model")
        print(f"📊 Memory efficient: 256D vectors")
        print(f"🎯 Ready for ultra-fast production use!")
        
        return True
        
    except Exception as e:
        print(f"❌ API test failed: {e}")
        
        # Provide helpful error messages
        if "authentication" in str(e).lower() or "api key" in str(e).lower():
            print(f"\n💡 API Key Issues:")
            print(f"   1. Check your API key is correct")
            print(f"   2. Ensure you have sufficient credits")
            print(f"   3. Verify API key permissions")
            
        elif "rate limit" in str(e).lower():
            print(f"\n💡 Rate Limit Issues:")
            print(f"   1. Wait a moment and try again")
            print(f"   2. Reduce batch size")
            print(f"   3. Check your usage limits")
            
        elif "network" in str(e).lower() or "connection" in str(e).lower():
            print(f"\n💡 Network Issues:")
            print(f"   1. Check your internet connection")
            print(f"   2. Try again in a moment")
            print(f"   3. Check firewall settings")
        
        return False


def test_environment_setup():
    """Test environment setup for ultra-fast 256D project."""
    print(f"\n{'='*60}")
    print(f"🔧 TESTING ENVIRONMENT SETUP")
    print(f"{'='*60}")
    
    # Check required files
    required_files = [
        'src/openai_small_256d_embedder.py',
        'src/document_chunker.py',
        'src/faiss_indexer.py',
        'build_index.py',
        'document_search.py',
        'chatbot.py',
        'data/IndiVillage_Tech_Solutions_Overview.txt',
        'data/faq.txt'
    ]
    
    missing_files = []
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠️  Missing files: {len(missing_files)}")
        return False
    
    # Check .env file
    if os.path.exists('.env'):
        print(f"✅ .env file found")
    else:
        print(f"⚠️  .env file not found")
        print(f"💡 Create .env file from template:")
        print(f"   copy env_template.txt .env")
        print(f"   # Then edit .env and add your API key")
    
    # Check Python packages
    try:
        import openai
        import faiss
        import numpy as np
        from dotenv import load_dotenv
        print(f"✅ Required packages available")
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        return False
    
    print(f"\n✅ Environment setup looks good!")
    return True


def main():
    """Main function to run all tests."""
    print(f"🧪 Ultra-Fast OpenAI Small 256D API Test Suite")
    
    # Test environment setup
    if not test_environment_setup():
        print(f"\n❌ Environment setup issues found. Please fix them first.")
        return
    
    # Test API connection
    if test_api_connection():
        print(f"\n🎉 All tests passed! Ultra-fast 256D system ready!")
        print(f"\n🚀 Next steps:")
        print(f"   1. Run: python build_index.py")
        print(f"   2. Run: python document_search.py")
        print(f"   3. Run: python chatbot.py")
    else:
        print(f"\n❌ API tests failed. Please check your configuration.")


if __name__ == "__main__":
    main()

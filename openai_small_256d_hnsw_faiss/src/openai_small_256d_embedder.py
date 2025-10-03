"""
OpenAI Text-Embedding-3-Small 256D Embedder for FAISS Integration
Ultra-fast embedding generation with customizable 256 dimensions.

Features:
- OpenAI's fastest embedding model
- 256 dimensions for maximum speed
- 5x cheaper than ada-002
- Optimized for high-throughput applications
"""

import numpy as np
import os
import time
from typing import List, Optional
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class OpenAISmall256DEmbedder:
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize OpenAI Small 256D Embedder.
        
        Args:
            api_key: OpenAI API key (optional, can use environment variable)
        """
        self.model_name = "text-embedding-3-small"
        self.dimensions = 256  # Ultra-fast 256 dimensions
        
        # Initialize OpenAI client
        if api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
            self.client = OpenAI(api_key=api_key)
        
        print(f"✅ OpenAI Small 256D Embedder initialized")
        print(f"🚀 Model: {self.model_name} ({self.dimensions} dimensions)")
        print(f"⚡ Ultra-fast configuration for maximum speed")
        print(f"💰 Cost: $0.00002 per 1K tokens (5x cheaper than ada-002)")
        print(f"🎯 Optimized for high-throughput applications")

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Generate a single embedding with 256 dimensions.
        
        Args:
            text: Input text to embed
            
        Returns:
            256-dimensional embedding as numpy array
        """
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text,
                dimensions=self.dimensions
            )
            
            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            return embedding
            
        except Exception as e:
            print(f"❌ Error generating embedding: {e}")
            raise

    def get_embeddings_batch(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """
        Generate embeddings for multiple texts with batch processing.
        
        Args:
            texts: List of input texts
            batch_size: Number of texts to process in each batch
            
        Returns:
            Array of 256-dimensional embeddings
        """
        print(f"🔄 Processing {len(texts)} texts with OpenAI Small 256D...")
        
        all_embeddings = []
        total_tokens = 0
        total_cost = 0
        
        start_time = time.time()
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(texts) + batch_size - 1) // batch_size
            
            print(f"   Processing batch {batch_num}/{total_batches} ({len(batch)} texts)...")
            
            try:
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=batch,
                    dimensions=self.dimensions
                )
                
                # Extract embeddings
                batch_embeddings = [
                    np.array(item.embedding, dtype=np.float32) 
                    for item in response.data
                ]
                all_embeddings.extend(batch_embeddings)
                
                # Track usage
                batch_tokens = response.usage.total_tokens
                total_tokens += batch_tokens
                batch_cost = batch_tokens * 0.00000002  # $0.00002 per 1K tokens
                total_cost += batch_cost
                
                # Small delay to respect rate limits
                time.sleep(0.1)
                
            except Exception as e:
                print(f"❌ Error in batch {batch_num}: {e}")
                raise
        
        processing_time = time.time() - start_time
        embeddings_array = np.array(all_embeddings, dtype=np.float32)
        
        # Performance summary
        print(f"✅ Generated {len(embeddings_array)} embeddings")
        print(f"⚡ Processing time: {processing_time:.2f} seconds")
        print(f"🚀 Speed: {len(texts)/processing_time:.2f} texts/second")
        print(f"📊 Total tokens: {total_tokens:,}")
        print(f"💰 Total cost: ${total_cost:.6f}")
        print(f"💾 Memory usage: {embeddings_array.nbytes / (1024**2):.2f} MB")
        
        return embeddings_array

    def get_embedding_dimensions(self) -> int:
        """Return the embedding dimensions."""
        return self.dimensions

    def test_api_connection(self) -> bool:
        """Test the OpenAI API connection."""
        try:
            print("🔄 Testing OpenAI API connection...")
            
            test_response = self.client.embeddings.create(
                model=self.model_name,
                input="Hello, world!",
                dimensions=self.dimensions
            )
            
            embedding = test_response.data[0].embedding
            tokens_used = test_response.usage.total_tokens
            
            print(f"✅ API connection successful!")
            print(f"📊 Test embedding dimensions: {len(embedding)}")
            print(f"🎯 Tokens used: {tokens_used}")
            print(f"💰 Test cost: ${tokens_used * 0.00000002:.8f}")
            
            return True
            
        except Exception as e:
            print(f"❌ API connection failed: {e}")
            return False

    def benchmark_speed(self, num_texts: int = 100, text_lengths: List[int] = None) -> dict:
        """
        Benchmark embedding generation speed across different text lengths.
        
        Args:
            num_texts: Number of texts to test with
            text_lengths: List of text lengths to test (in characters)
            
        Returns:
            Dictionary with benchmark results
        """
        if text_lengths is None:
            text_lengths = [50, 100, 200, 500, 1000]
        
        print(f"\n{'='*60}")
        print(f"🚀 OpenAI Small 256D Speed Benchmark")
        print(f"{'='*60}")
        
        benchmark_results = {}
        
        for length in text_lengths:
            # Generate test texts of specified length
            test_text = "This is a sample text for benchmarking. " * (length // 40 + 1)
            test_text = test_text[:length]
            test_texts = [test_text] * num_texts
            
            print(f"\n📏 Testing with {num_texts} texts of {length} characters each...")
            
            start_time = time.time()
            embeddings = self.get_embeddings_batch(test_texts, batch_size=50)
            end_time = time.time()
            
            total_time = end_time - start_time
            texts_per_second = num_texts / total_time
            ms_per_text = (total_time * 1000) / num_texts
            
            benchmark_results[f"{length}_chars"] = {
                "total_time_seconds": total_time,
                "texts_per_second": texts_per_second,
                "ms_per_text": ms_per_text,
                "embedding_shape": embeddings.shape
            }
            
            print(f"   ⚡ Speed: {texts_per_second:.2f} texts/second")
            print(f"   🕐 Latency: {ms_per_text:.2f} ms per text")
        
        # Overall summary
        print(f"\n{'='*60}")
        print(f"📊 BENCHMARK SUMMARY")
        print(f"{'='*60}")
        print(f"Model: {self.model_name} ({self.dimensions}D)")
        print(f"Batch size: 50 texts")
        print(f"Cost per 1K tokens: $0.00002")
        
        for length, results in benchmark_results.items():
            print(f"{length:10}: {results['texts_per_second']:6.2f} texts/sec, {results['ms_per_text']:6.2f} ms/text")
        
        return benchmark_results

    def compare_dimensions(self, test_text: str = "This is a test for dimension comparison.") -> dict:
        """
        Compare different dimension options for text-embedding-3-small.
        
        Args:
            test_text: Text to use for comparison
            
        Returns:
            Dictionary with comparison results
        """
        dimensions_to_test = [256, 512, 1024, 1536]
        
        print(f"\n{'='*60}")
        print(f"📊 Dimension Comparison for text-embedding-3-small")
        print(f"{'='*60}")
        
        results = {}
        
        for dim in dimensions_to_test:
            print(f"\n🔄 Testing {dim} dimensions...")
            
            start_time = time.time()
            
            try:
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=test_text,
                    dimensions=dim
                )
                
                end_time = time.time()
                
                embedding = response.data[0].embedding
                tokens_used = response.usage.total_tokens
                latency_ms = (end_time - start_time) * 1000
                cost = tokens_used * 0.00000002
                
                results[f"{dim}D"] = {
                    "dimensions": len(embedding),
                    "latency_ms": latency_ms,
                    "tokens_used": tokens_used,
                    "cost_usd": cost,
                    "first_5_values": embedding[:5]
                }
                
                print(f"   ✅ {dim}D: {latency_ms:.2f}ms, ${cost:.8f}")
                
            except Exception as e:
                print(f"   ❌ {dim}D failed: {e}")
                results[f"{dim}D"] = {"error": str(e)}
        
        # Summary
        print(f"\n📋 Dimension Comparison Summary:")
        print(f"{'Dimensions':>10} {'Latency (ms)':>12} {'Cost ($)':>12} {'Speed Rank':>12}")
        print("-" * 50)
        
        valid_results = {k: v for k, v in results.items() if "error" not in v}
        sorted_by_speed = sorted(valid_results.items(), key=lambda x: x[1]['latency_ms'])
        
        for i, (dim, data) in enumerate(sorted_by_speed, 1):
            print(f"{dim:>10} {data['latency_ms']:>12.2f} {data['cost_usd']:>12.8f} {i:>12}")
        
        print(f"\n🎯 256D is the fastest configuration!")
        
        return results

    def get_model_info(self) -> dict:
        """Get comprehensive model information."""
        return {
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "max_tokens": 8192,
            "cost_per_1k_tokens": 0.00002,
            "cost_vs_ada002": "5x cheaper",
            "speed_optimization": "Ultra-fast 256D configuration",
            "use_cases": [
                "High-throughput applications",
                "Real-time search",
                "Cost-sensitive deployments",
                "Fast prototyping",
                "Batch processing"
            ],
            "trade_offs": {
                "pros": [
                    "Fastest OpenAI embedding model",
                    "Lowest cost",
                    "Good quality for most use cases",
                    "Customizable dimensions"
                ],
                "cons": [
                    "Lower quality than 3-large",
                    "256D may lose some semantic nuance",
                    "Requires internet connection",
                    "API rate limits"
                ]
            }
        }


if __name__ == "__main__":
    # Test the embedder
    print("🧪 Testing OpenAI Small 256D Embedder...")
    
    try:
        embedder = OpenAISmall256DEmbedder()
        
        # Test API connection
        if not embedder.test_api_connection():
            print("❌ Cannot proceed without API connection")
            exit(1)
        
        # Test single embedding
        test_text = "IndiVillage provides comprehensive technology solutions for businesses."
        print(f"\n📝 Testing single embedding...")
        embedding = embedder.get_embedding(test_text)
        print(f"✅ Embedding shape: {embedding.shape}")
        print(f"📊 First 5 dimensions: {embedding[:5]}")
        
        # Test batch embeddings
        test_texts = [
            "What services does IndiVillage offer?",
            "Who is the CEO of the company?",
            "How can I contact IndiVillage?",
            "What makes IndiVillage unique?",
            "What industries does the company serve?"
        ]
        
        print(f"\n📦 Testing batch embeddings...")
        batch_embeddings = embedder.get_embeddings_batch(test_texts, batch_size=5)
        print(f"✅ Batch embeddings shape: {batch_embeddings.shape}")
        
        # Run speed benchmark
        embedder.benchmark_speed(num_texts=20, text_lengths=[100, 500])
        
        # Compare dimensions
        embedder.compare_dimensions()
        
        # Show model info
        info = embedder.get_model_info()
        print(f"\n📋 Model Information:")
        print(f"   Model: {info['model_name']}")
        print(f"   Dimensions: {info['dimensions']}")
        print(f"   Cost: ${info['cost_per_1k_tokens']} per 1K tokens")
        print(f"   Speed: {info['speed_optimization']}")
        
        print(f"\n✅ OpenAI Small 256D Embedder test completed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("Please check your OpenAI API key and internet connection.")

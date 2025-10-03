"""
Compare OpenAI Small vs Large Embedding Models
Performance and cost comparison between text-embedding-3-small and text-embedding-3-large.
"""

import os
import sys
import time
from typing import Dict, List

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from document_search import SmallDocumentSearch

def compare_dimension_configs():
    """Compare different dimension configurations for the small model."""
    print("🔬 COMPARING OPENAI SMALL MODEL DIMENSION CONFIGURATIONS")
    print("=" * 70)
    
    # Different dimension configurations
    configs = [
        (256, "Ultra Fast", "Lowest cost, fastest processing"),
        (512, "Fast", "Good balance of speed and quality"),
        (1024, "Balanced", "Better quality, moderate cost"),
        (1536, "High Quality", "Best quality for small model")
    ]
    
    test_queries = [
        "What services does IndiVillage offer?",
        "Who founded the company?",
        "contact information",
        "awards and recognition"
    ]
    
    results = {}
    
    for dimensions, config_name, description in configs:
        print(f"\n🧪 Testing {config_name} Configuration ({dimensions}D)")
        print(f"📝 {description}")
        print("-" * 50)
        
        try:
            # Initialize search system
            search_system = SmallDocumentSearch(dimensions=dimensions)
            search_system.load_index()
            
            config_results = []
            total_time = 0
            
            for query in test_queries:
                result = search_system.search_with_timing(query, k=3)
                config_results.append(result)
                total_time += result['search_time_ms']
                
                print(f"Query: '{query}'")
                print(f"  ⚡ Time: {result['search_time_ms']:.2f} ms")
                print(f"  📊 Top score: {result['results'][0]['score']:.4f}")
            
            avg_time = total_time / len(test_queries)
            results[dimensions] = {
                'config_name': config_name,
                'avg_time_ms': avg_time,
                'total_time_ms': total_time,
                'results': config_results
            }
            
            print(f"\n📈 Summary for {config_name}:")
            print(f"  Average time: {avg_time:.2f} ms")
            print(f"  Total time: {total_time:.2f} ms")
            
        except FileNotFoundError:
            print(f"❌ Index not found for {dimensions}D. Please build index first.")
        except Exception as e:
            print(f"❌ Error testing {config_name}: {e}")
    
    # Summary comparison
    if results:
        print(f"\n{'='*70}")
        print("📊 DIMENSION CONFIGURATION COMPARISON SUMMARY")
        print(f"{'='*70}")
        
        print(f"{'Config':<15} {'Dimensions':<12} {'Avg Time (ms)':<15} {'Performance':<15}")
        print("-" * 70)
        
        for dimensions, data in results.items():
            config_name = data['config_name']
            avg_time = data['avg_time_ms']
            
            # Performance rating based on time
            if avg_time < 500:
                performance = "Excellent"
            elif avg_time < 1000:
                performance = "Good"
            elif avg_time < 2000:
                performance = "Fair"
            else:
                performance = "Slow"
            
            print(f"{config_name:<15} {dimensions:<12} {avg_time:<15.2f} {performance:<15}")
        
        # Cost analysis
        print(f"\n💰 COST ANALYSIS:")
        print(f"All configurations use text-embedding-3-small: $0.00002 per 1K tokens")
        print(f"Cost per query (assuming ~100 tokens): ~$0.000002")
        print(f"Monthly cost (1000 queries/day): ~$0.06")

def compare_with_large_model():
    """Compare small model with large model (if available)."""
    print(f"\n{'='*70}")
    print("🆚 COMPARING SMALL vs LARGE MODELS")
    print(f"{'='*70}")
    
    # Check if large model project exists
    large_model_path = "../openai_text_embedding_3_large_faiss_project"
    
    if not os.path.exists(large_model_path):
        print("❌ Large model project not found.")
        print("   Expected path: openai_text_embedding_3_large_faiss_project")
        return
    
    # Add large model to path
    sys.path.append(os.path.join(large_model_path, 'src'))
    
    try:
        # Import large model components
        from openai_embedder import OpenAIEmbedder
        from faiss_indexer import FAISSIndexer as LargeFAISSIndexer
        
        print("✅ Large model components found")
        
        # Comparison table
        comparison_data = [
            ["Feature", "text-embedding-3-small", "text-embedding-3-large"],
            ["Dimensions", "256-1536 (customizable)", "3072 (fixed)"],
            ["Cost per 1K tokens", "$0.00002", "$0.00013"],
            ["Cost ratio", "1x (baseline)", "6.5x more expensive"],
            ["Performance", "MIRACL: 44.0%, MTEB: 62.3%", "Higher (premium)"],
            ["Use case", "Cost-effective, balanced", "Maximum accuracy"],
            ["Token limit", "8,192", "8,192"],
            ["Best for", "Production, high volume", "Critical accuracy needs"]
        ]
        
        print("\n📊 MODEL COMPARISON TABLE:")
        print("-" * 80)
        for row in comparison_data:
            print(f"{row[0]:<20} | {row[1]:<25} | {row[2]:<25}")
            if row[0] == "Feature":
                print("-" * 80)
        
        print(f"\n💡 RECOMMENDATIONS:")
        print(f"• Use SMALL model for: High-volume applications, cost-sensitive projects")
        print(f"• Use LARGE model for: Critical accuracy requirements, premium applications")
        print(f"• Cost difference: Large model is 6.5x more expensive per query")
        print(f"• Performance: Large model offers higher accuracy, small model offers great value")
        
    except ImportError as e:
        print(f"❌ Could not import large model components: {e}")
        print("   Please ensure the large model project is properly set up.")

def main():
    """Main comparison function."""
    print("🚀 OPENAI EMBEDDING MODELS COMPARISON TOOL")
    print("=" * 70)
    
    # Compare dimension configurations
    compare_dimension_configs()
    
    # Compare with large model
    compare_with_large_model()
    
    print(f"\n✅ Comparison complete!")
    print(f"💡 Choose the configuration that best fits your needs:")
    print(f"   • 256D: Ultra-fast, lowest cost")
    print(f"   • 512D: Good balance")
    print(f"   • 1024D: Better quality")
    print(f"   • 1536D: Best quality for small model")

if __name__ == "__main__":
    main()

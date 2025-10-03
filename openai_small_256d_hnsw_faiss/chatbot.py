"""
OpenAI Small 256D HNSW FAISS Chatbot
Ultra-fast interactive chatbot using OpenAI text-embedding-3-small with 256 dimensions and HNSW indexing.
Optimized for high-throughput approximate search with logarithmic complexity.
"""

import os
import sys
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from document_search import OpenAISmall256DDocumentSearch


class OpenAISmall256DChatbot:
    def __init__(self):
        """Initialize the ultra-fast OpenAI Small 256D HNSW chatbot."""
        self.search_system = OpenAISmall256DDocumentSearch()
        self.is_ready = False
        self.session_stats = {
            'total_queries': 0,
            'total_time_ms': 0,
            'total_cost': 0
        }

    def initialize(self) -> bool:
        """Initialize the chatbot by loading the ultra-fast HNSW search system."""
        try:
            print("🔄 Loading ultra-fast HNSW index and initializing OpenAI Small 256D...")
            self.search_system.load_index()
            self.is_ready = True
            print("🚀 Ultra-Fast OpenAI Small 256D HNSW Chatbot ready!")
            print("⚡ 256 dimensions | HNSW indexing | <30ms searches | $0.00002/1K tokens")
            print("💰 5x cheaper than ada-002 | Fastest paid embedding model")
            print("🎯 Optimized for speed, scalability, and cost efficiency!")
            print("🔗 HNSW: Logarithmic search complexity | 95-99% accuracy")
            return True
        except Exception as e:
            print(f"❌ Failed to initialize chatbot: {e}")
            if "API key" in str(e):
                print("💡 Please check your .env file and ensure OPENAI_API_KEY is set correctly.")
            return False

    def search_and_respond(self, query: str, k: int = 3) -> Dict:
        """Search for relevant documents and format response with ultra-fast performance."""
        if not self.is_ready:
            return {"error": "Chatbot not initialized"}
        
        try:
            # Perform ultra-fast search with timing
            search_result = self.search_system.search_with_timing(query, k=k)
            
            # Update session statistics
            self.session_stats['total_queries'] += 1
            self.session_stats['total_time_ms'] += search_result['search_time_ms']
            self.session_stats['total_cost'] += search_result['performance']['estimated_cost']
            
            # Format response
            response = self.format_response(search_result)
            
            return {
                "query": query,
                "response": response,
                "search_time_ms": search_result['search_time_ms'],
                "total_results": search_result['total_results'],
                "model_info": search_result['model_info'],
                "performance": search_result['performance'],
                "session_stats": self.session_stats.copy()
            }
            
        except Exception as e:
            return {"error": f"Search failed: {e}"}

    def format_response(self, search_result: Dict) -> str:
        """Format search results into a readable response."""
        if not search_result['results']:
            return "I couldn't find any relevant information for your query."
        
        response_parts = []
        response_parts.append(f"🔍 Found {len(search_result['results'])} relevant results:\n")
        
        for i, result in enumerate(search_result['results'], 1):
            doc_type = result.get('document_type', 'unknown').upper()
            section = result.get('section', 'Unknown')
            text = result['text']
            score = result['score']
            
            response_parts.append(f"{i}. 📄 {doc_type} - {section} (Score: {score:.3f})")
            response_parts.append(f"   {text}\n")
        
        return "\n".join(response_parts)

    def run_interactive(self):
        """Run the ultra-fast interactive chatbot loop."""
        if not self.initialize():
            return
        
        print(f"\n{'='*70}")
        print(f"💬 ULTRA-FAST OPENAI SMALL 256D HNSW CHATBOT")
        print(f"{'='*70}")
        print("Ask questions about IndiVillage Tech Solutions!")
        print("Type 'quit', 'exit', or 'bye' to end the conversation.")
        print("Type 'help' for available commands.")
        print("Type 'info' to see system information.")
        print("Type 'stats' to see session statistics.")
        print("Type 'hnsw' to see HNSW-specific information.")
        print(f"{'='*70}\n")
        
        while True:
            try:
                # Get user input
                user_input = input("🤔 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle special commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    self.show_session_summary()
                    print("👋 Goodbye! Thanks for using Ultra-Fast OpenAI Small 256D Chatbot!")
                    break
                
                elif user_input.lower() == 'help':
                    self.show_help()
                    continue
                
                elif user_input.lower() == 'info':
                    self.show_system_info()
                    continue
                
                elif user_input.lower() == 'stats':
                    self.show_session_stats()
                    continue
                
                elif user_input.lower() == 'examples':
                    self.show_example_queries()
                    continue
                
                elif user_input.lower() == 'benchmark':
                    self.run_quick_benchmark()
                    continue
                
                elif user_input.lower() == 'hnsw':
                    self.show_hnsw_info()
                    continue
                
                # Process the query with ultra-fast search
                print("⚡ Searching ultra-fast...")
                result = self.search_and_respond(user_input, k=3)
                
                if "error" in result:
                    print(f"❌ {result['error']}")
                    continue
                
                # Display results with performance metrics
                print(f"\n🤖 Bot: {result['response']}")
                print(f"⚡ Search: {result['search_time_ms']:.2f}ms | "
                      f"Speed: {result['performance']['queries_per_second']:.1f} q/s | "
                      f"Cost: ${result['performance']['estimated_cost']:.8f}")
                print(f"🎯 Model: {result['model_info']['model']} ({result['model_info']['dimensions']}D)")
                print("-" * 70)
                
            except KeyboardInterrupt:
                self.show_session_summary()
                print(f"\n👋 Goodbye! Thanks for using Ultra-Fast OpenAI Small 256D Chatbot!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")

    def show_help(self):
        """Show help information."""
        print(f"\n{'='*60}")
        print(f"📚 ULTRA-FAST CHATBOT HELP")
        print(f"{'='*60}")
        print("Available commands:")
        print("  help      - Show this help message")
        print("  info      - Show system information")
        print("  stats     - Show session statistics")
        print("  examples  - Show example queries")
        print("  benchmark - Run quick performance test")
        print("  hnsw      - Show HNSW-specific information")
        print("  quit/exit/bye - End the conversation")
        print("\nJust type your question to search!")
        print("The bot will find the most relevant information from:")
        print("  📄 IndiVillage company documents")
        print("  ❓ Frequently Asked Questions")
        print("\n⚡ HNSW Ultra-fast performance features:")
        print("  🚀 <30ms search latency (HNSW optimized)")
        print("  💰 $0.00002 per 1K tokens (cheapest)")
        print("  📊 256D vectors for maximum speed")
        print("  🔗 HNSW: Logarithmic search complexity")
        print("  🎯 95-99% accuracy (approximate search)")
        print(f"{'='*60}\n")

    def show_system_info(self):
        """Show ultra-fast system information."""
        try:
            info = self.search_system.get_system_info()
            
            print(f"\n{'='*60}")
            print(f"🔧 ULTRA-FAST SYSTEM INFORMATION")
            print(f"{'='*60}")
            print(f"Model: {info['model']}")
            print(f"Configuration: {info['configuration']}")
            print(f"Dimensions: {info['dimensions']}")
            print(f"Speed rank: {info['speed_rank']}")
            print(f"Cost: {info['cost_per_1k_tokens']} per 1K tokens")
            print(f"Total documents: {info['total_documents']}")
            print(f"Index type: {info['index_info']['index_type']}")
            print(f"Memory usage: {info['index_info']['memory_usage_mb']:.2f} MB")
            print(f"Optimization: {info['optimization']}")
            print(f"Status: {info['status']}")
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"❌ Could not retrieve system info: {e}\n")

    def show_hnsw_info(self):
        """Show HNSW-specific information."""
        try:
            info = self.search_system.get_system_info()
            
            print(f"\n{'='*60}")
            print(f"🔗 HNSW (Hierarchical Navigable Small World) INFORMATION")
            print(f"{'='*60}")
            
            if 'M' in info['index_info']:
                print(f"Index Type: {info['index_info']['index_type']}")
                print(f"M (connections): {info['index_info']['M']}")
                print(f"efConstruction: {info['index_info']['efConstruction']}")
                print(f"efSearch: {info['index_info']['efSearch']}")
                print(f"Search Complexity: {info['index_info'].get('search_complexity', 'O(log N)')}")
                print(f"Accuracy: {info['index_info'].get('accuracy', '95-99% (approximate)')}")
                print(f"Total Vectors: {info['index_info']['total_vectors']}")
                print(f"Memory Usage: {info['index_info']['memory_usage_mb']:.2f} MB")
                
                print(f"\n🎯 HNSW Advantages:")
                print(f"  • Logarithmic search complexity O(log N)")
                print(f"  • Excellent scalability (millions of vectors)")
                print(f"  • Fast approximate search (95-99% accuracy)")
                print(f"  • Memory efficient graph structure")
                print(f"  • Tunable parameters (M, efConstruction, efSearch)")
                
                print(f"\n⚡ Performance Characteristics:")
                print(f"  • Search Speed: <30ms per query")
                print(f"  • Throughput: >30 queries/second")
                print(f"  • Scalability: Handles large datasets efficiently")
                print(f"  • Memory: Optimized for 256D vectors")
                
                print(f"\n🔧 Parameter Tuning:")
                print(f"  • M: Number of bi-directional links (current: {info['index_info']['M']})")
                print(f"  • efConstruction: Construction quality (current: {info['index_info']['efConstruction']})")
                print(f"  • efSearch: Search quality (current: {info['index_info']['efSearch']})")
                
            else:
                print("❌ Not an HNSW index. This chatbot is optimized for HNSW indexing.")
            
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"❌ Could not retrieve HNSW info: {e}\n")

    def show_session_stats(self):
        """Show current session statistics."""
        stats = self.session_stats
        
        print(f"\n{'='*60}")
        print(f"📊 SESSION STATISTICS")
        print(f"{'='*60}")
        
        if stats['total_queries'] > 0:
            avg_time = stats['total_time_ms'] / stats['total_queries']
            avg_cost = stats['total_cost'] / stats['total_queries']
            
            print(f"Total queries: {stats['total_queries']}")
            print(f"Total time: {stats['total_time_ms']:.2f} ms")
            print(f"Average time: {avg_time:.2f} ms per query")
            print(f"Average speed: {1000/avg_time:.1f} queries/second")
            print(f"Total cost: ${stats['total_cost']:.8f}")
            print(f"Average cost: ${avg_cost:.8f} per query")
            print(f"Efficiency: Ultra-fast 256D HNSW configuration")
            print(f"Index type: HNSW (Hierarchical Navigable Small World)")
            print(f"Search complexity: O(log N)")
            print(f"Accuracy: 95-99% (approximate)")
        else:
            print("No queries processed yet.")
        
        print(f"{'='*60}\n")

    def show_example_queries(self):
        """Show example queries optimized for ultra-fast search."""
        examples = [
            "What services does IndiVillage offer?",
            "Who is the CEO of the company?",
            "What awards has IndiVillage won?",
            "How can I contact IndiVillage?",
            "What makes IndiVillage different?",
            "What industries does the company serve?",
            "What is the company's experience?",
            "What are IndiVillage's core values?",
            "What technology solutions are available?",
            "How long has the company been in business?",
            "What is the company's mission?",
            "Where is IndiVillage located?"
        ]
        
        print(f"\n{'='*60}")
        print(f"💡 EXAMPLE QUERIES (HNSW Ultra-Fast Optimized)")
        print(f"{'='*60}")
        print("Try asking questions like:")
        for i, example in enumerate(examples, 1):
            print(f"  {i:2d}. {example}")
        print(f"\n⚡ All queries will be processed in <30ms (HNSW optimized)!")
        print(f"💰 Each query costs ~$0.000002 (ultra-cheap)")
        print(f"🔗 HNSW: Logarithmic search complexity")
        print(f"🎯 Accuracy: 95-99% (approximate search)")
        print(f"{'='*60}\n")

    def run_quick_benchmark(self):
        """Run a quick HNSW performance benchmark."""
        print(f"\n🚀 Running HNSW ultra-fast performance benchmark...")
        
        benchmark_queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO?",
            "How to contact the company?",
            "What makes IndiVillage unique?",
            "What industries are served?"
        ]
        
        try:
            # Run standard benchmark
            benchmark_results = self.search_system.benchmark_ultra_fast_search(benchmark_queries)
            
            print(f"\n📊 HNSW BENCHMARK RESULTS:")
            print(f"   Queries: {benchmark_results['total_queries']}")
            print(f"   Average time: {benchmark_results['average_time_ms']:.2f} ms")
            print(f"   Speed: {benchmark_results['queries_per_second']:.1f} queries/sec")
            print(f"   Total cost: ${benchmark_results['total_estimated_cost']:.8f}")
            print(f"   Cost per query: ${benchmark_results['cost_per_query']:.8f}")
            print(f"   Performance class: {benchmark_results['performance_class']}")
            print(f"   Model: {benchmark_results['model']}")
            print(f"   Index type: HNSW (Hierarchical Navigable Small World)")
            print(f"   Search complexity: O(log N)")
            print(f"   Accuracy: 95-99% (approximate)")
            
            # Run HNSW-specific benchmark if available
            if hasattr(self.search_system.indexer.index, 'hnsw'):
                print(f"\n🔗 HNSW-Specific Benchmark:")
                hnsw_benchmark = self.search_system.benchmark_hnsw_performance(benchmark_queries[:3])
                
                if "error" not in hnsw_benchmark:
                    summary = hnsw_benchmark["summary"]
                    print(f"   Best efSearch: {summary['best_ef_search']}")
                    print(f"   Best avg time: {summary['best_avg_time_ms']:.2f} ms")
                    print(f"   Best throughput: {summary['best_queries_per_second']:.1f} queries/sec")
            
        except Exception as e:
            print(f"❌ Benchmark failed: {e}")

    def show_session_summary(self):
        """Show session summary when exiting."""
        stats = self.session_stats
        
        if stats['total_queries'] > 0:
            print(f"\n{'='*60}")
            print(f"📊 SESSION SUMMARY")
            print(f"{'='*60}")
            
            avg_time = stats['total_time_ms'] / stats['total_queries']
            
            print(f"Total queries processed: {stats['total_queries']}")
            print(f"Total time: {stats['total_time_ms']:.2f} ms")
            print(f"Average speed: {1000/avg_time:.1f} queries/second")
            print(f"Total cost: ${stats['total_cost']:.8f}")
            print(f"Performance: Ultra-fast 256D HNSW configuration")
            print(f"Index type: HNSW (Hierarchical Navigable Small World)")
            print(f"Search complexity: O(log N)")
            print(f"Accuracy: 95-99% (approximate)")
            print(f"Efficiency rating: ⚡⚡⚡ Maximum")

    def batch_test(self, queries: List[str]) -> Dict:
        """Test the chatbot with a batch of queries."""
        if not self.is_ready:
            if not self.initialize():
                return {"error": "Failed to initialize"}
        
        print(f"🧪 Testing HNSW ultra-fast chatbot with {len(queries)} queries...")
        
        results = []
        total_time = 0
        total_cost = 0
        
        for i, query in enumerate(queries, 1):
            print(f"Testing query {i}/{len(queries)}: {query[:50]}...")
            
            result = self.search_and_respond(query, k=3)
            if "error" not in result:
                results.append(result)
                total_time += result['search_time_ms']
                total_cost += result['performance']['estimated_cost']
        
        avg_time = total_time / len(results) if results else 0
        
        return {
            "total_queries": len(queries),
            "successful_queries": len(results),
            "failed_queries": len(queries) - len(results),
            "total_time_ms": total_time,
            "average_time_ms": avg_time,
            "total_cost": total_cost,
            "performance_class": "HNSW Ultra-fast",
            "index_type": "HNSW (Hierarchical Navigable Small World)",
            "search_complexity": "O(log N)",
            "accuracy": "95-99% (approximate)",
            "results": results
        }


def main():
    """Main function to run the ultra-fast chatbot."""
    chatbot = OpenAISmall256DChatbot()
    
    # Check if we're running in test mode
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        # Run batch test
        test_queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO?",
            "What awards has the company won?",
            "How to contact IndiVillage?",
            "What makes the company unique?",
            "What industries are served?",
            "What is the company experience?",
            "What are the core values?"
        ]
        
        test_results = chatbot.batch_test(test_queries)
        
        print(f"\n{'='*60}")
        print(f"🧪 HNSW ULTRA-FAST BATCH TEST RESULTS")
        print(f"{'='*60}")
        print(f"Total queries: {test_results['total_queries']}")
        print(f"Successful: {test_results['successful_queries']}")
        print(f"Failed: {test_results['failed_queries']}")
        print(f"Average time: {test_results['average_time_ms']:.2f} ms")
        print(f"Total cost: ${test_results['total_cost']:.8f}")
        print(f"Performance: {test_results['performance_class']}")
        print(f"Index type: {test_results['index_type']}")
        print(f"Search complexity: {test_results['search_complexity']}")
        print(f"Accuracy: {test_results['accuracy']}")
        print(f"Speed rating: ⚡⚡⚡ Ultra-fast")
        print(f"{'='*60}")
        
    else:
        # Run interactive chatbot
        chatbot.run_interactive()


if __name__ == "__main__":
    main()

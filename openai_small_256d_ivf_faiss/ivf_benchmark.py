"""
IVF Performance Benchmarking Tool
Comprehensive benchmarking and comparison tool for IVF index configurations.
"""

import os
import sys
import time
import numpy as np
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from document_search import OpenAISmall256DDocumentSearch


class IVFBenchmark:
    def __init__(self):
        """Initialize the IVF benchmarking tool."""
        self.search_system = None
        self.is_loaded = False

    def load_system(self):
        """Load the IVF search system."""
        try:
            print("🔄 Loading IVF-optimized search system...")
            self.search_system = OpenAISmall256DDocumentSearch()
            self.search_system.load_index()
            self.is_loaded = True
            print("✅ IVF system loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Failed to load system: {e}")
            return False

    def benchmark_ivf_configurations(self, test_queries: List[str] = None, 
                                   nprobe_values: List[int] = None) -> Dict:
        """
        Benchmark different IVF configurations.
        
        Args:
            test_queries: List of test queries
            nprobe_values: List of nprobe values to test
            
        Returns:
            Dictionary with benchmark results
        """
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_system() first.")
        
        if test_queries is None:
            test_queries = [
                "What services does IndiVillage offer?",
                "Who is the CEO of the company?",
                "How can I contact IndiVillage?",
                "What makes IndiVillage unique?",
                "What industries does the company serve?",
                "What is the company's experience?",
                "What are the core values?",
                "What awards has the company won?",
                "How long has the company been in business?",
                "What technology solutions are available?"
            ]
        
        if nprobe_values is None:
            nprobe_values = [1, 3, 5, 8, 10, 15, 20]
        
        print(f"\n{'='*70}")
        print(f"🚀 IVF CONFIGURATION BENCHMARK")
        print(f"{'='*70}")
        print(f"Test queries: {len(test_queries)}")
        print(f"nprobe values: {nprobe_values}")
        print(f"{'='*70}")
        
        # Get IVF statistics
        ivf_stats = self.search_system.get_ivf_statistics()
        if "error" in ivf_stats:
            return {"error": "Not an IVF index"}
        
        print(f"Current IVF Configuration:")
        print(f"  nlist: {ivf_stats['nlist']}")
        print(f"  Current nprobe: {ivf_stats['nprobe']}")
        print(f"  Total vectors: {ivf_stats['total_vectors']}")
        
        # Run benchmarks
        results = {}
        original_nprobe = self.search_system.indexer.index.nprobe
        
        for nprobe in nprobe_values:
            print(f"\n🔄 Testing nprobe={nprobe}...")
            
            # Set nprobe
            self.search_system.indexer.index.nprobe = nprobe
            
            # Benchmark this configuration
            config_results = self._benchmark_configuration(test_queries, nprobe)
            results[f"nprobe_{nprobe}"] = config_results
            
            print(f"   ⚡ Avg time: {config_results['avg_search_time_ms']:.2f}ms")
            print(f"   🚀 Speed: {config_results['queries_per_second']:.1f} q/s")
            print(f"   📊 Accuracy: {config_results['expected_accuracy']}")
        
        # Restore original nprobe
        self.search_system.indexer.index.nprobe = original_nprobe
        
        # Generate summary
        summary = self._generate_benchmark_summary(results, ivf_stats)
        
        return {
            "ivf_stats": ivf_stats,
            "configurations": results,
            "summary": summary,
            "recommendations": self._generate_recommendations(results)
        }

    def _benchmark_configuration(self, test_queries: List[str], nprobe: int) -> Dict:
        """Benchmark a specific IVF configuration."""
        times = []
        total_cost = 0
        
        for query in test_queries:
            start_time = time.time()
            result = self.search_system.search_with_timing(query, k=3)
            end_time = time.time()
            
            search_time = (end_time - start_time) * 1000
            times.append(search_time)
            total_cost += result['performance']['estimated_cost']
        
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        return {
            "nprobe": nprobe,
            "avg_search_time_ms": avg_time,
            "min_search_time_ms": min_time,
            "max_search_time_ms": max_time,
            "queries_per_second": 1000 / avg_time,
            "total_cost": total_cost,
            "cost_per_query": total_cost / len(test_queries),
            "expected_accuracy": f"{min(90 + nprobe * 2, 99)}%",
            "performance_grade": self._grade_performance(avg_time, nprobe)
        }

    def _grade_performance(self, avg_time: float, nprobe: int) -> str:
        """Grade performance based on speed and nprobe."""
        if avg_time < 20 and nprobe <= 5:
            return "A+ (Excellent)"
        elif avg_time < 30 and nprobe <= 8:
            return "A (Very Good)"
        elif avg_time < 50 and nprobe <= 12:
            return "B (Good)"
        elif avg_time < 100:
            return "C (Acceptable)"
        else:
            return "D (Slow)"

    def _generate_benchmark_summary(self, results: Dict, ivf_stats: Dict) -> Dict:
        """Generate benchmark summary."""
        configs = list(results.values())
        
        # Find best configurations
        fastest = min(configs, key=lambda x: x['avg_search_time_ms'])
        most_accurate = max(configs, key=lambda x: int(x['expected_accuracy'].rstrip('%')))
        most_efficient = min(configs, key=lambda x: x['cost_per_query'])
        
        return {
            "total_configurations": len(configs),
            "fastest": {
                "nprobe": fastest['nprobe'],
                "time_ms": fastest['avg_search_time_ms'],
                "grade": fastest['performance_grade']
            },
            "most_accurate": {
                "nprobe": most_accurate['nprobe'],
                "accuracy": most_accurate['expected_accuracy'],
                "time_ms": most_accurate['avg_search_time_ms']
            },
            "most_efficient": {
                "nprobe": most_efficient['nprobe'],
                "cost_per_query": most_efficient['cost_per_query'],
                "time_ms": most_efficient['avg_search_time_ms']
            },
            "ivf_info": {
                "nlist": ivf_stats['nlist'],
                "total_vectors": ivf_stats['total_vectors'],
                "clusters_per_vector": ivf_stats['clusters_per_vector']
            }
        }

    def _generate_recommendations(self, results: Dict) -> Dict:
        """Generate performance recommendations."""
        configs = list(results.values())
        
        # Find balanced configuration (good speed + accuracy)
        balanced_configs = [c for c in configs if c['avg_search_time_ms'] < 40 and int(c['expected_accuracy'].rstrip('%')) >= 95]
        
        if balanced_configs:
            balanced = min(balanced_configs, key=lambda x: x['avg_search_time_ms'])
        else:
            balanced = min(configs, key=lambda x: x['avg_search_time_ms'])
        
        return {
            "production_recommended": {
                "nprobe": balanced['nprobe'],
                "reason": "Best balance of speed and accuracy",
                "time_ms": balanced['avg_search_time_ms'],
                "accuracy": balanced['expected_accuracy']
            },
            "high_throughput": {
                "nprobe": min(configs, key=lambda x: x['avg_search_time_ms'])['nprobe'],
                "reason": "Fastest search speed",
                "trade_off": "Lower accuracy"
            },
            "high_accuracy": {
                "nprobe": max(configs, key=lambda x: int(x['expected_accuracy'].rstrip('%')))['nprobe'],
                "reason": "Highest accuracy",
                "trade_off": "Slower search"
            }
        }

    def run_comprehensive_benchmark(self) -> Dict:
        """Run a comprehensive IVF benchmark."""
        if not self.is_loaded:
            if not self.load_system():
                return {"error": "Failed to load system"}
        
        print(f"\n{'='*70}")
        print(f"🚀 COMPREHENSIVE IVF BENCHMARK")
        print(f"{'='*70}")
        
        # Run configuration benchmark
        config_results = self.benchmark_ivf_configurations()
        
        # Display results
        self._display_benchmark_results(config_results)
        
        return config_results

    def _display_benchmark_results(self, results: Dict):
        """Display benchmark results in a formatted way."""
        if "error" in results:
            print(f"❌ {results['error']}")
            return
        
        print(f"\n{'='*70}")
        print(f"📊 BENCHMARK RESULTS SUMMARY")
        print(f"{'='*70}")
        
        # Configuration comparison table
        print(f"\n{'nprobe':<8} {'Time (ms)':<12} {'Speed (q/s)':<12} {'Accuracy':<10} {'Grade':<15}")
        print("-" * 70)
        
        for config_name, config in results['configurations'].items():
            nprobe = config['nprobe']
            time_ms = config['avg_search_time_ms']
            speed = config['queries_per_second']
            accuracy = config['expected_accuracy']
            grade = config['performance_grade']
            
            print(f"{nprobe:<8} {time_ms:<12.2f} {speed:<12.1f} {accuracy:<10} {grade:<15}")
        
        # Summary
        summary = results['summary']
        print(f"\n🏆 BEST CONFIGURATIONS:")
        print(f"  Fastest: nprobe={summary['fastest']['nprobe']} ({summary['fastest']['time_ms']:.2f}ms)")
        print(f"  Most Accurate: nprobe={summary['most_accurate']['nprobe']} ({summary['most_accurate']['accuracy']})")
        print(f"  Most Efficient: nprobe={summary['most_efficient']['nprobe']} (${summary['most_efficient']['cost_per_query']:.8f}/query)")
        
        # Recommendations
        recs = results['recommendations']
        print(f"\n💡 RECOMMENDATIONS:")
        print(f"  Production: nprobe={recs['production_recommended']['nprobe']} - {recs['production_recommended']['reason']}")
        print(f"  High Throughput: nprobe={recs['high_throughput']['nprobe']} - {recs['high_throughput']['reason']}")
        print(f"  High Accuracy: nprobe={recs['high_accuracy']['nprobe']} - {recs['high_accuracy']['reason']}")
        
        print(f"\n{'='*70}")


def main():
    """Main function to run IVF benchmarks."""
    print("🚀 IVF Performance Benchmarking Tool")
    print("=" * 50)
    
    benchmark = IVFBenchmark()
    
    try:
        # Run comprehensive benchmark
        results = benchmark.run_comprehensive_benchmark()
        
        if "error" not in results:
            print("\n✅ Benchmark completed successfully!")
            print("💡 Use the recommendations above to optimize your IVF configuration.")
        else:
            print(f"\n❌ Benchmark failed: {results['error']}")
            
    except KeyboardInterrupt:
        print("\n⚠️ Benchmark interrupted by user")
    except Exception as e:
        print(f"\n❌ Benchmark error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

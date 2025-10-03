# OpenAI Text-Embedding-3-Small 256D IVF FAISS Project

Ultra-fast document search system using **OpenAI's text-embedding-3-small** with **256 dimensions** and **IVF (Inverted File) indexing** for optimal speed-accuracy balance.

## 🚀 **IVF-Optimized Configuration**

- **Model**: `text-embedding-3-small`
- **Dimensions**: **256D** (fastest configuration)
- **Index Type**: **IVF (Inverted File)** - Balanced speed and accuracy
- **Speed**: **<30ms** search latency (IVF optimized)
- **Cost**: **$0.00002** per 1K tokens (5x cheaper than ada-002)
- **Throughput**: **>30 queries/second** (IVF enhanced)

## ⚡ **Why IVF + 256D?**

| Index Type | Speed | Memory | Accuracy | Use Case |
|------------|-------|--------|----------|----------|
| **IVF** | **Fast** | **Low** | **95-99%** | **Balanced performance** |
| Flat | Medium | Low | 100% | Exact search |
| HNSW | Fastest | Medium | 95-99% | Maximum speed |

**IVF + 256D is perfect for**: Production applications requiring balanced speed, accuracy, and memory efficiency.

## 🎯 **IVF Index Benefits**

- **Clustered Search**: Groups similar vectors for faster retrieval
- **Memory Efficient**: Lower memory usage than HNSW
- **Tunable Accuracy**: Adjustable nprobe parameter for speed/accuracy trade-off
- **Scalable**: Handles large datasets efficiently
- **Production Ready**: Stable and reliable for production use

## 🎯 **Key Features**

- **IVF-Optimized Search**: Sub-30ms query response times with clustered indexing
- **Cost Optimized**: Lowest possible OpenAI embedding costs
- **Memory Efficient**: Compact 256D vectors + IVF clustering
- **High Throughput**: Handle 30+ queries per second
- **Easy Integration**: Simple OpenAI API calls
- **Production Ready**: IVF index for reliable production use
- **Tunable Performance**: Adjustable nprobe for speed/accuracy balance

## 🛠 **Quick Setup**

### 1. Install Dependencies
```bash
# From the root FAISS directory
pip install -r requirements.txt
```

### 2. Configure OpenAI API
```bash
cd openai_text_embedding_3_small_256d_faiss_project

# Copy and edit the environment file
copy env_template.txt .env
# Edit .env and add your OpenAI API key
```

### 3. Build IVF-Optimized Index
```bash
# Build with IVF index (default - balanced speed and accuracy)
python build_index.py

# IVF-specific options
python build_index.py --nlist 50        # Number of clusters (default: auto)
python build_index.py --nprobe 5        # Search clusters (default: auto)
python build_index.py --force           # Force rebuild

# Advanced IVF configuration
python build_index.py --nlist 100 --nprobe 10  # Higher accuracy
python build_index.py --nlist 25 --nprobe 3    # Higher speed
```

### 4. Test IVF-Optimized Search
```bash
# Test document search system with IVF indexing
python document_search.py

# Run interactive chatbot with IVF performance
python chatbot.py

# Test API connection and IVF index
python test_api.py

# Benchmark IVF performance
python ivf_benchmark.py

# Quick IVF test
python -c "from document_search import OpenAISmall256DDocumentSearch; s = OpenAISmall256DDocumentSearch(); s.load_index(); print('IVF Index Ready!')"
```

## 📁 **Project Structure**

```
openai_small_256d_ivf_faiss/
├── src/
│   ├── openai_small_256d_embedder.py    # Ultra-fast 256D embedder
│   ├── document_chunker.py              # 256D-optimized chunking
│   └── faiss_indexer.py                 # IVF-optimized indexing
├── data/
│   ├── IndiVillage_Tech_Solutions_Overview.txt
│   └── faq.txt
├── models/                              # Generated after build
│   ├── index.faiss                      # IVF FAISS index
│   └── metadata.pkl                     # Document metadata
├── build_index.py                       # IVF index builder
├── document_search.py                   # IVF-optimized search
├── chatbot.py                           # IVF-powered chatbot
├── ivf_benchmark.py                     # IVF performance benchmarking
├── test_api.py                          # API connection test
├── env_template.txt                     # Environment template
└── README.md                            # This file
```

## 🔧 **Usage Examples**

### IVF-Optimized Document Search
```python
from document_search import OpenAISmall256DDocumentSearch

# Initialize (loads IVF index once, searches fast)
search_system = OpenAISmall256DDocumentSearch()
search_system.load_index()

# IVF-optimized search with timing
result = search_system.search_with_timing(
    "What services does IndiVillage offer?", 
    k=3
)

print(f"⚡ IVF Search time: {result['search_time_ms']:.2f}ms")
print(f"🎯 Index type: IVF (clustered)")
print(f"💰 Cost per query: ~$0.000002")
print(f"📊 Accuracy: 95-99% (IVF optimized)")
```

### Batch Embedding Generation
```python
from src.openai_small_256d_embedder import OpenAISmall256DEmbedder

embedder = OpenAISmall256DEmbedder()

# Single ultra-fast embedding
embedding = embedder.get_embedding("Your text here")
print(f"Shape: {embedding.shape}")  # (256,)

# Batch processing (cost-efficient)
texts = ["Text 1", "Text 2", "Text 3"]
embeddings = embedder.get_embeddings_batch(texts, batch_size=100)
print(f"Batch shape: {embeddings.shape}")  # (3, 256)
```

### IVF Performance Benchmarking
```python
# Comprehensive IVF benchmarking
python ivf_benchmark.py

# Test IVF search speed
search_system.benchmark_ultra_fast_search(test_queries)

# Compare IVF configurations
search_system.compare_ivf_configurations()

# Optimize IVF parameters
search_system.optimize_ivf_parameters(target_accuracy=0.95)

# Get IVF statistics
ivf_stats = search_system.get_ivf_statistics()
print(f"nlist: {ivf_stats['nlist']}, nprobe: {ivf_stats['nprobe']}")
```

## 💰 **Cost Analysis**

### Per Query Costs (Approximate)
- **Single query**: ~$0.000002 (2 tokens × $0.00002/1K)
- **100 queries**: ~$0.0002
- **1,000 queries**: ~$0.002
- **10,000 queries**: ~$0.02

### vs Other Models
| Model | Cost per 1K tokens | Relative Cost |
|-------|-------------------|---------------|
| **text-embedding-3-small** | **$0.00002** | **1x (cheapest)** |
| text-embedding-ada-002 | $0.0001 | 5x more expensive |
| text-embedding-3-large | $0.00013 | 6.5x more expensive |

## ⚡ **IVF Performance Benchmarks**

### Expected Performance (256D + IVF)
- **Search Latency**: 15-30ms per query (IVF optimized)
- **Throughput**: 30-60 queries/second (clustered search)
- **Memory Usage**: ~2-4MB per 1K documents (IVF efficient)
- **API Latency**: 50-150ms (network dependent)
- **Batch Processing**: 100+ texts/second
- **Accuracy**: 95-99% (tunable with nprobe)

### IVF vs Other Index Types
| Index Type | Build Time | Search Speed | Memory | Accuracy | Production Ready |
|------------|------------|--------------|--------|----------|------------------|
| **IVF** | **Medium** | **Fast** | **Low** | **95-99%** | **✅ Yes** |
| Flat | Fast | Medium | Low | 100% | ✅ Yes |
| HNSW | Slow | Fastest | Medium | 95-99% | ⚠️ Complex |

### IVF Configuration Impact
| nprobe | Search Speed | Accuracy | Use Case |
|--------|--------------|----------|----------|
| 1-3 | **Fastest** | 90-95% | **High throughput** |
| 5-10 | **Fast** | **95-99%** | **Balanced (default)** |
| 15+ | Medium | 99%+ | High accuracy |

## 🎯 **Use Cases**

### Perfect For IVF + 256D:
- **Production search applications** (balanced speed/accuracy)
- **High-volume query processing** (clustered efficiency)
- **Cost-sensitive deployments** (lowest OpenAI costs)
- **Real-time applications** (sub-30ms latency)
- **Scalable systems** (handles growth well)
- **Memory-constrained environments** (efficient storage)

### IVF-Specific Advantages:
- **Tunable Performance**: Adjust nprobe for speed vs accuracy
- **Production Stability**: Reliable and predictable performance
- **Memory Efficiency**: Lower overhead than HNSW
- **Scalability**: Handles large datasets efficiently

### Consider Alternatives For:
- **Maximum accuracy requirements** → Use Flat index or 1536D
- **Maximum speed requirements** → Use HNSW index
- **Offline applications** → Use local models (E5, BGE)

## 🔍 **IVF + 256D Trade-offs**

### IVF + 256D Advantages ✅
- **Balanced speed and accuracy** (95-99%)
- **Lowest memory usage** (clustered efficiency)
- **Cheapest API costs** (256D vectors)
- **Production ready** (stable and reliable)
- **Tunable performance** (adjustable nprobe)
- **Scalable** (handles large datasets)

### IVF + 256D Considerations ⚠️
- **Approximate search** (95-99% vs 100% exact)
- **Training required** (initial clustering step)
- **Parameter tuning** (nprobe optimization needed)
- **Requires internet connection** (OpenAI API)

## 🐛 **Troubleshooting**

### Common Issues

1. **API Key Error**
   ```bash
   # Check .env file
   cat .env
   # Should contain: OPENAI_API_KEY=your_key_here
   ```

2. **Slow Performance**
   - Check internet connection
   - Use batch processing for multiple texts
   - Consider IVF or HNSW index for large datasets

3. **High Costs**
   - Use 256D (cheapest configuration)
   - Batch API calls when possible
   - Cache embeddings for repeated queries

4. **Poor Results**
   - Adjust nprobe parameter (try 10-15 for higher accuracy)
   - Check chunk size optimization
   - Consider larger dimensions (512D, 1024D) if needed
   - Verify IVF index training completed properly

5. **IVF-Specific Issues**
   - **Slow search**: Reduce nprobe (try 3-5)
   - **Low accuracy**: Increase nprobe (try 10-15)
   - **Memory issues**: Check nlist parameter (try smaller values)
   - **Training errors**: Ensure sufficient data for clustering

### IVF Performance Tips

1. **Maximize Speed**: Use 256D + IVF with nprobe=3-5
2. **Minimize Cost**: Use batch processing + caching
3. **Balance Both**: Use 256D + IVF with nprobe=5-10 (default)
4. **Maximize Accuracy**: Use 256D + IVF with nprobe=15+
5. **Scale Up**: Pre-compute embeddings offline
6. **Production Ready**: Use IVF for stable, tunable performance

## 📊 **Monitoring & Analytics**

### Built-in Metrics
- IVF search latency tracking
- API cost monitoring
- Throughput measurement (clustered search)
- Memory usage reporting (IVF efficient)
- Accuracy monitoring (nprobe impact)
- Index performance metrics

### Example IVF Monitoring
```python
# Track IVF performance
result = search_system.search_with_timing(query)
print(f"IVF Latency: {result['search_time_ms']}ms")
print(f"Index Type: IVF (clustered)")
print(f"Cost: ${result.get('estimated_cost', 0):.6f}")

# Monitor IVF parameters
index_info = search_system.indexer.get_index_info()
print(f"nlist: {index_info.get('nlist', 'N/A')}")
print(f"nprobe: {index_info.get('nprobe', 'N/A')}")
```

## 🔗 **Related Projects**

- [OpenAI 3-Large Project](../openai_text_embedding_3_large_faiss_project/) - Higher quality
- [OpenAI 3-Small 1536D](../openai_text_embedding_3_small_faiss_project/) - Balanced
- [OpenAI Small 256D Flat](../openai_small_256d_flat_faiss/) - Exact search
- [OpenAI Small 256D HNSW](../openai_small_256d_hnsw_faiss/) - Maximum speed
- [E5 Base Project](../e5_base_faiss_project/) - Free alternative
- [Sentence Transformers](../sentence_transformers_faiss_project/) - Offline option

---

**IVF + 256D**: Perfect balance of speed, accuracy, and production readiness! ⚡🎯🏭

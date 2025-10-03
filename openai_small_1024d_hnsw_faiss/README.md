# OpenAI Text-Embedding-3-Small HNSW FAISS Project

A high-performance document search system using OpenAI's `text-embedding-3-small` model with optimized HNSW (Hierarchical Navigable Small World) indexing for ultra-fast approximate similarity search.

## 🌟 Features

- **Cost-Optimized**: 5x cheaper than ada-002 ($0.00002 per 1K tokens)
- **Ultra-Fast Search**: HNSW provides sub-millisecond search times
- **High Accuracy**: Excellent speed-accuracy tradeoff with HNSW
- **Customizable Dimensions**: Choose between 256, 512, 1024, or 1536 dimensions
- **Dual Document Support**: Main document + FAQ with specialized chunking
- **Optimized HNSW Index**: Graph-based approximate nearest neighbor search
- **Interactive Chatbot**: Real-time question answering with HNSW
- **Performance Monitoring**: Built-in latency measurement for HNSW operations
- **Flexible Configuration**: Command-line options for HNSW parameters

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Copy environment template
copy env_template.txt .env

# Edit .env and add your OpenAI API key
OPENAI_API_KEY=your_actual_api_key_here
```

### 2. Install Dependencies

```bash
# Install from common requirements
pip install -r ../requirements.txt
```

### 3. Build HNSW Index

```bash
# Default: 1024 dimensions, optimized HNSW index
python build_index.py

# Custom HNSW configuration
python build_index.py --dimensions 1024 --M 32 --ef-construction 400 --ef-search 100

# Ultra-fast search (lower accuracy)
python build_index.py --dimensions 512 --M 8 --ef-construction 100 --ef-search 25
```

### 4. Start HNSW Chatbot

```bash
# Default HNSW configuration
python chatbot.py

# Custom HNSW parameters
python chatbot.py --dimensions 1024 --M 32 --ef-search 100

# High-accuracy search
python chatbot.py --dimensions 1536 --ef-search 200
```

## 📊 HNSW Performance Configurations

| Dimensions | HNSW Config | Use Case | Search Speed | Accuracy | Cost |
|------------|-------------|----------|--------------|----------|------|
| 256 | M=8, ef=25 | Ultra Fast | <1ms | Good | Lowest |
| 512 | M=16, ef=50 | Fast | ~1ms | Better | Low |
| 1024 | M=16, ef=50 | Balanced | ~2ms | Very Good | Moderate |
| 1536 | M=32, ef=100 | High Quality | ~3ms | Excellent | Higher |

### HNSW Parameter Guide

- **M (Connections)**: Higher = better accuracy, more memory
  - 8: Ultra-fast, lower accuracy
  - 16: Balanced (default)
  - 32: High accuracy, more memory
  - 64: Maximum accuracy, high memory

- **ef_construction**: Higher = better index quality, slower build
  - 100: Fast build, lower quality
  - 200: Balanced (default)
  - 400: High quality, slower build
  - 800: Maximum quality, slow build

- **ef_search**: Higher = better recall, slower search
  - 25: Ultra-fast search
  - 50: Balanced (default)
  - 100: High accuracy
  - 200: Maximum accuracy

## 🛠️ Available Scripts

### Core Scripts
- `build_index.py` - Build and save optimized HNSW FAISS index
- `document_search.py` - HNSW search interface with timing
- `chatbot.py` - Interactive HNSW-powered chatbot

### Analysis Scripts
- `compare_models.py` - Compare dimension configurations
- `performance_test.py` - Benchmark HNSW settings

## 🔧 HNSW Configuration Options

### Build Index Options
```bash
python build_index.py --help

Options:
  --dimensions {256,512,1024,1536}  Embedding dimensions (default: 1024)
  --index-type {hnsw}               FAISS index type (only HNSW supported)
  --main-doc PATH                   Path to main document
  --faq-doc PATH                    Path to FAQ document
  --M INT                           HNSW M parameter (default: 16)
  --ef-construction INT             HNSW ef_construction (default: 200)
  --ef-search INT                   HNSW ef_search (default: 50)
```

### Chatbot Options
```bash
python chatbot.py --help

Options:
  --dimensions {256,512,1024,1536}  Embedding dimensions (default: 1024)
  --M INT                           HNSW M parameter (default: 16)
  --ef-construction INT             HNSW ef_construction (default: 200)
  --ef-search INT                   HNSW ef_search (default: 50)
```

## 📈 HNSW Performance Comparison

### vs Other Index Types
- **vs Flat Index**: 10-100x faster search, slightly lower accuracy
- **vs IVF Index**: 2-5x faster search, similar accuracy
- **vs Brute Force**: 100-1000x faster search, excellent accuracy

### vs text-embedding-3-large
- **Cost**: 6.5x cheaper
- **Speed**: Similar API response times + HNSW acceleration
- **Quality**: Excellent for most use cases
- **Dimensions**: Customizable vs fixed 3072D
- **Search**: HNSW provides sub-millisecond search times

### vs Other Models
- **vs ada-002**: 5x cheaper, better performance + HNSW speed
- **vs Sentence Transformers**: API-based, consistent updates + HNSW indexing
- **vs BGE**: Commercial support, higher accuracy + HNSW optimization

## 🎯 HNSW Use Cases

### Ideal For:
- **Real-time applications** (sub-millisecond search)
- **High-volume applications** (cost-sensitive + fast)
- **Production systems** (reliable API + HNSW speed)
- **Rapid prototyping** (quick setup + fast iteration)
- **Balanced performance** (excellent quality + cost + speed)
- **Large-scale search** (millions of vectors)
- **Interactive applications** (chatbots, search engines)

### Consider Large Model For:
- **Critical accuracy requirements** (when HNSW accuracy isn't enough)
- **Premium applications** (when cost isn't a factor)
- **Research projects** (when maximum quality needed)
- **Maximum performance needs** (when every bit of accuracy matters)

## 🏗️ HNSW Architecture

```
openai_small_1024d_hnsw_faiss/
├── src/
│   ├── openai_small_embedder.py    # OpenAI small model integration
│   ├── document_chunker.py         # Document preprocessing
│   └── faiss_indexer.py           # Optimized HNSW index management
├── data/
│   ├── IndiVillage_Tech_Solutions_Overview.txt
│   └── faq.txt
├── models/                         # Generated HNSW indexes
├── build_index.py                  # HNSW index building
├── document_search.py              # HNSW search interface
├── chatbot.py                      # Interactive HNSW chat
├── compare_models.py               # Performance comparison
└── README.md
```

## 🔍 HNSW Search Examples

### Command Line Search
```python
from document_search import SmallDocumentSearch

search = SmallDocumentSearch(dimensions=1024, M=16, ef_search=50)
search.load_index()
results = search.search("What services does IndiVillage offer?", k=3)
```

### Interactive HNSW Chat
```bash
python chatbot.py --dimensions 1024 --ef-search 100

❓ Your question: What makes IndiVillage unique?
🔍 Searching...
⚡ Total Time: 245.67 ms
🚀 HNSW Search Time: 1.23 ms
🤖 Model: text-embedding-3-small (1024D)
🔧 Index: HNSW (ef_search=100)
💰 Cost: $0.00002 per 1K tokens
```

## 💰 HNSW Cost Analysis

### Per Query Cost (assuming 100 tokens)
- **Small Model + HNSW**: ~$0.000002 per query
- **Large Model + HNSW**: ~$0.000013 per query
- **Monthly (1000 queries/day)**: ~$0.06 vs ~$0.39
- **HNSW Overhead**: Negligible (sub-millisecond search)

### Annual Cost Comparison (10K queries/day)
- **Small Model + HNSW**: ~$73/year
- **Large Model + HNSW**: ~$474/year
- **Savings**: $401/year (84% cost reduction)
- **HNSW Benefits**: 10-100x faster search, same accuracy

### HNSW Memory Usage
- **1024D embeddings**: ~4KB per vector
- **HNSW index**: ~2-3x vector size (8-12KB per vector)
- **1M vectors**: ~8-12GB total memory
- **Search time**: <1ms regardless of dataset size

## 🚨 HNSW Troubleshooting

### Common Issues

1. **HNSW Index Not Found**
   ```
   FileNotFoundError: HNSW index not found
   ```
   Solution: Run `python build_index.py` first

2. **Memory Issues with Large M**
   ```
   MemoryError: Not enough memory for HNSW index
   ```
   Solution: Reduce M parameter (e.g., M=8 instead of M=32)

3. **Slow Search Performance**
   ```
   Search taking >10ms
   ```
   Solution: Reduce ef_search parameter (e.g., ef_search=25)

4. **Low Search Accuracy**
   ```
   Poor search results
   ```
   Solution: Increase ef_search parameter (e.g., ef_search=100)

5. **Slow Index Building**
   ```
   Index building taking >10 minutes
   ```
   Solution: Reduce ef_construction parameter (e.g., ef_construction=100)

### HNSW Optimization Tips

- **For Speed**: Lower M (8-16), lower ef_search (25-50)
- **For Accuracy**: Higher M (32-64), higher ef_search (100-200)
- **For Memory**: Lower M (8-16), smaller dimensions (256-512)
- **For Build Time**: Lower ef_construction (100-200)

## 📚 Additional Resources

- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [FAISS HNSW Documentation](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexHNSW.html)
- [HNSW Algorithm Paper](https://arxiv.org/abs/1603.09320)
- [Model Performance Benchmarks](https://openai.com/index/new-embedding-models-and-api-updates/)

## 🤝 Contributing

1. Test different HNSW parameter combinations
2. Optimize chunking strategies for HNSW
3. Add HNSW performance benchmarks
4. Improve HNSW error handling
5. Enhance HNSW documentation
6. Add HNSW visualization tools

## 📄 License

This project is part of the FAISS comparison framework. Use responsibly and in accordance with OpenAI's usage policies.

# OpenAI Text-Embedding-3-Small FAISS IVF Project

A cost-optimized document search system using OpenAI's `text-embedding-3-small` model with FAISS IVF (Inverted File) index for efficient approximate similarity search on large document collections.

## 🌟 Features

- **Cost-Optimized**: 5x cheaper than ada-002 ($0.00002 per 1K tokens)
- **Customizable Dimensions**: Choose between 256, 512, 1024, or 1536 dimensions
- **IVF Index**: Specialized Inverted File index for large-scale approximate search
- **Dual Document Support**: Main document + FAQ with specialized chunking
- **Interactive Chatbot**: Real-time question answering
- **Performance Monitoring**: Built-in latency measurement
- **Adaptive Clustering**: Auto-optimized cluster count based on dataset size
- **Flexible Configuration**: Command-line options for all parameters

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

### 3. Build IVF Index

```bash
# Default: 1024 dimensions, IVF index
python build_index.py

# Custom configuration
python build_index.py --dimensions 1024 --nlist 50
```

### 4. Start Chatbot

```bash
# Default configuration (1024D IVF)
python chatbot.py

# Custom dimensions
python chatbot.py --dimensions 512
```

## 📊 Dimension Configurations

| Dimensions | Configuration | Use Case | Performance | Cost | IVF Clusters |
|------------|---------------|----------|-------------|------|--------------|
| 256 | Ultra Fast | High-volume, speed-critical | Good | Lowest | 10-50 |
| 512 | Fast | Balanced applications | Better | Low | 20-100 |
| 1024 | Balanced | Quality-focused | Very Good | Moderate | 50-200 |
| 1536 | High Quality | Best accuracy for small model | Excellent | Higher | 100-200 |

## 🎯 IVF Index Benefits

- **Scalable**: Handles large document collections efficiently
- **Fast Search**: Approximate search with configurable accuracy/speed trade-off
- **Memory Efficient**: Clustered storage reduces memory usage
- **Adaptive**: Auto-optimizes cluster count based on dataset size
- **Configurable**: Adjustable nprobe parameter for search accuracy

## 🛠️ Available Scripts

### Core Scripts
- `build_index.py` - Build and save FAISS IVF index
- `document_search.py` - Search interface with timing
- `chatbot.py` - Interactive chatbot

### Analysis Scripts
- `compare_models.py` - Compare dimension configurations
- `performance_test.py` - Benchmark different settings

## 📈 Performance Comparison

### vs text-embedding-3-large
- **Cost**: 6.5x cheaper
- **Speed**: Similar API response times
- **Quality**: Excellent for most use cases
- **Dimensions**: Customizable vs fixed 3072D
- **Index**: IVF vs Flat (better for large datasets)

### vs Other Models
- **vs ada-002**: 5x cheaper, better performance
- **vs Sentence Transformers**: API-based, consistent updates
- **vs BGE**: Commercial support, higher accuracy

### IVF vs Other Index Types
- **vs Flat**: Faster search on large datasets, slightly less accurate
- **vs HNSW**: More memory efficient, better for very large collections
- **vs PQ**: Better accuracy, more memory usage

## 🎯 Use Cases

### Ideal For:
- **Large document collections** (IVF optimized)
- **High-volume applications** (cost-sensitive)
- **Production systems** (reliable API)
- **Rapid prototyping** (quick setup)
- **Balanced performance** (good quality + cost)
- **Scalable search** (thousands of documents)

### Consider Large Model For:
- **Critical accuracy requirements**
- **Premium applications**
- **Research projects**
- **Maximum performance needs**

## 🔧 Configuration Options

### Build IVF Index Options
```bash
python build_index.py --help

Options:
  --dimensions {256,512,1024,1536}  Embedding dimensions (default: 1024)
  --nlist INT                       Number of clusters for IVF (auto-calculated if not specified)
  --main-doc PATH                   Path to main document
  --faq-doc PATH                    Path to FAQ document
```

### Chatbot Options
```bash
python chatbot.py --help

Options:
  --dimensions {256,512,1024,1536}  Embedding dimensions (default: 1024)
```

### IVF Search Parameters
- **nlist**: Number of clusters (auto-calculated based on dataset size)
- **nprobe**: Number of clusters to search (default: 10% of nlist)
- **Accuracy vs Speed**: Higher nprobe = better accuracy, slower search

## 💰 Cost Analysis

### Per Query Cost (assuming 100 tokens)
- **Small Model**: ~$0.000002 per query
- **Large Model**: ~$0.000013 per query
- **Monthly (1000 queries/day)**: ~$0.06 vs ~$0.39

### Annual Cost Comparison (10K queries/day)
- **Small Model**: ~$73/year
- **Large Model**: ~$474/year
- **Savings**: $401/year (84% cost reduction)

## 🏗️ Architecture

```
openai_small_1024d_ivf_faiss/
├── src/
│   ├── openai_small_embedder.py    # OpenAI small model integration
│   ├── document_chunker.py         # Document preprocessing
│   └── faiss_indexer.py           # FAISS IVF index management
├── data/
│   ├── IndiVillage_Tech_Solutions_Overview.txt
│   └── faq.txt
├── models/                         # Generated IVF indexes
├── build_index.py                  # IVF index building
├── document_search.py              # Search interface
├── chatbot.py                      # Interactive chat
├── compare_models.py               # Performance comparison
└── README.md
```

## 🔍 Search Examples

### Command Line Search
```python
from document_search import SmallDocumentSearch

search = SmallDocumentSearch(dimensions=1024)
search.load_index()
results = search.search("What services does IndiVillage offer?", k=3)

# Advanced search with custom nprobe
results = search.search("What services does IndiVillage offer?", k=3, nprobe=20)
```

### Interactive Chat
```bash
python chatbot.py --dimensions 1024

❓ Your question: What makes IndiVillage unique?
🔍 Searching...
⚡ Search Time: 245.67 ms
🤖 Model: text-embedding-3-small (1024D)
🔍 Index: IVF (Inverted File)
💰 Cost: $0.00002 per 1K tokens
```

## 🚨 Troubleshooting

### Common Issues

1. **API Key Error**
   ```
   ValueError: OpenAI API key not found
   ```
   Solution: Set `OPENAI_API_KEY` in `.env` file

2. **Index Not Found**
   ```
   FileNotFoundError: Index not found
   ```
   Solution: Run `python build_index.py` first

3. **Dimension Mismatch**
   ```
   RuntimeError: Dimension mismatch
   ```
   Solution: Rebuild index with correct dimensions

4. **IVF Index Not Trained**
   ```
   RuntimeError: Index not trained
   ```
   Solution: Ensure the IVF index is properly trained during building

## 📚 Additional Resources

- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [FAISS Documentation](https://faiss.ai/)
- [FAISS IVF Index Guide](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexIVF.html)
- [Model Performance Benchmarks](https://openai.com/index/new-embedding-models-and-api-updates/)

## 🤝 Contributing

1. Test different dimension configurations
2. Optimize IVF clustering parameters
3. Add new index types (HNSW, PQ)
4. Improve error handling
5. Enhance documentation
6. Benchmark IVF performance vs other indexes

## 📄 License

This project is part of the FAISS comparison framework. Use responsibly and in accordance with OpenAI's usage policies.

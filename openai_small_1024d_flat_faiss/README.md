# OpenAI Text-Embedding-3-Small 1024D FAISS Flat Project

A cost-optimized document search system using OpenAI's `text-embedding-3-small` model with **1024 dimensions** and **FAISS flat indexing** for efficient exact similarity search.

## 🌟 Features

- **Cost-Optimized**: 5x cheaper than ada-002 ($0.00002 per 1K tokens)
- **1024 Dimensions**: Balanced quality and performance
- **Dual Document Support**: Main document + FAQ with specialized chunking
- **FAISS Flat Index**: Exact similarity search with 100% accuracy
- **Interactive Chatbot**: Real-time question answering
- **Performance Monitoring**: Built-in latency measurement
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

### 3. Build Flat Index

```bash
# Build 1024D flat index (exact search)
python build_index.py
```

### 4. Start Chatbot

```bash
# Start with 1024D flat index
python chatbot.py
```

## 📊 1024D Configuration

| Dimension | Configuration | Use Case | Performance | Cost |
|-----------|---------------|----------|-------------|------|
| **1024** | **Balanced** | **Quality-focused applications** | **Very Good** | **Moderate** |

**1024D is perfect for**: Balanced applications requiring good quality with reasonable cost and performance.

## 🛠️ Available Scripts

### Core Scripts
- `build_index.py` - Build and save FAISS flat index
- `document_search.py` - Search interface with timing
- `chatbot.py` - Interactive chatbot

### Analysis Scripts
- `compare_models.py` - Compare dimension configurations
- `performance_test.py` - Benchmark different settings

## 📈 Performance Comparison

### vs text-embedding-3-large
- **Cost**: 6.5x cheaper
- **Speed**: Similar API response times
- **Quality**: Very good for most use cases
- **Dimensions**: 1024D vs fixed 3072D
- **Index**: Flat (exact) vs various types

### vs Other Models
- **vs ada-002**: 5x cheaper, better performance
- **vs Sentence Transformers**: API-based, consistent updates
- **vs BGE**: Commercial support, higher accuracy

## 🎯 Use Cases

### Ideal For:
- **High-volume applications** (cost-sensitive)
- **Production systems** (reliable API)
- **Rapid prototyping** (quick setup)
- **Balanced performance** (good quality + cost)
- **Exact search requirements** (100% accuracy)

### Consider Large Model For:
- **Critical accuracy requirements**
- **Premium applications**
- **Research projects**
- **Maximum performance needs**

## 🔧 Configuration Options

### Build Index Options
```bash
python build_index.py --help

Options:
  --main-doc PATH                   Path to main document
  --faq-doc PATH                    Path to FAQ document
```

### Chatbot Options
```bash
python chatbot.py --help

# Uses 1024D flat index by default
```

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
openai_text_embedding_3_small_1024d_flat_faiss_project/
├── src/
│   ├── openai_small_embedder.py    # OpenAI small model integration
│   ├── document_chunker.py         # Document preprocessing
│   └── faiss_indexer.py           # FAISS flat index management
├── data/
│   ├── IndiVillage_Tech_Solutions_Overview.txt
│   └── faq.txt
├── models/                         # Generated indexes
├── build_index.py                  # Flat index building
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
```

### Interactive Chat
```bash
python chatbot.py

❓ Your question: What makes IndiVillage unique?
🔍 Searching...
⚡ Search Time: 245.67 ms
🤖 Model: text-embedding-3-small (1024D)
🔍 Index: FLAT (exact search)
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
   Solution: Rebuild index (uses 1024D by default)

## 📚 Additional Resources

- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [FAISS Documentation](https://faiss.ai/)
- [Model Performance Benchmarks](https://openai.com/index/new-embedding-models-and-api-updates/)

## 🤝 Contributing

1. Test different chunking strategies
2. Optimize flat index performance
3. Improve error handling
4. Enhance documentation
5. Add performance benchmarks

## 📄 License

This project is part of the FAISS comparison framework. Use responsibly and in accordance with OpenAI's usage policies.

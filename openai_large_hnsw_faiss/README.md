# OpenAI FAISS HNSW Project

A high-performance document search system using OpenAI's `text-embedding-3-large` model with **FAISS HNSW indexing** for fast approximate similarity search.

## 🚀 Features

- **OpenAI Embeddings**: Uses the latest `text-embedding-3-large` model (3072 dimensions)
- **Dual Document Support**: Handles both main company documents and FAQ pairs
- **Specialized Chunking**: Different chunking strategies for different document types
- **FAISS HNSW Index**: Fast approximate similarity search with high accuracy
- **Interactive Chatbot**: Real-time query interface with latency measurement
- **Rate Limiting**: Built-in API rate limiting and batch processing

## 📁 Project Structure

```
openai_hnsw_faiss_project/
├── src/
│   ├── openai_embedder.py      # OpenAI API integration
│   ├── document_chunker.py     # Document chunking strategies
│   └── faiss_indexer.py        # FAISS HNSW index management
├── data/
│   ├── IndiVillage_Tech_Solutions_Overview.txt
│   └── faq.txt
├── models/                     # Generated index files
├── build_index.py             # HNSW index building script
├── document_search.py         # Search interface
├── chatbot.py                 # Interactive chatbot
├── requirements.txt           # Dependencies
└── env_template.txt          # Environment variables template
```

## 🛠️ Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up OpenAI API Key

1. Get your API key from [OpenAI Platform](https://platform.openai.com/account/api-keys)
2. Copy `env_template.txt` to `.env`
3. Add your API key to the `.env` file:

```bash
OPENAI_API_KEY=your_actual_api_key_here
```

### 3. Build the Index

```bash
python build_index.py
```

This will:
- Process both documents with specialized chunking
- Generate embeddings using OpenAI's `text-embedding-3-large` model
- Create a FAISS HNSW index with 3072-dimensional vectors
- Save the index and metadata to the `models/` folder

## 🔍 Usage

### Interactive Chatbot

```bash
python chatbot.py
```

### Programmatic Search

```python
from document_search import OpenAIDocumentSearch

# Initialize search system
search = OpenAIDocumentSearch()
search.load_index()

# Search for relevant content
results = search.search("What services does IndiVillage offer?", k=3)

for result in results:
    print(f"Score: {result['score']:.4f}")
    print(f"Type: {result['document_type']}")
    print(f"Content: {result['text']}")
```

### Test Search System

```bash
python document_search.py
```

## 🧠 Model Details

- **Embedding Model**: `text-embedding-3-large`
- **Dimensions**: 3072
- **Index Type**: HNSW (graph-based approximate search)
- **Similarity Metric**: Inner Product (for normalized embeddings)

## 📊 Performance

- **Batch Processing**: Handles large documents efficiently
- **Rate Limiting**: Respects OpenAI API limits (3000 requests/minute)
- **Memory Efficient**: Normalized embeddings for better similarity search
- **Fast Approximate Search**: Sub-millisecond search times with high accuracy

## 🔧 Configuration

### Index Type

This implementation uses **FAISS HNSW Index** for fast approximate similarity search:

- **Accuracy**: High (tunable with efSearch parameter)
- **Speed**: Fast approximate search
- **Memory**: Moderate to high
- **Best For**: Large datasets, speed-accuracy balance
- **Parameters**: M=32, efConstruction=200, efSearch=64

### Chunking Strategy

- **Main Document**: Section-based chunking with larger chunks (1000+ chars)
- **FAQ Document**: Q&A pair chunking for direct question matching

## 💡 Tips

1. **API Costs**: OpenAI embeddings cost ~$0.0001 per 1K tokens
2. **Batch Size**: Default batch size is 50 for optimal API usage
3. **Rate Limits**: Built-in delays prevent API rate limit issues
4. **Index Size**: HNSW index provides excellent speed-accuracy balance for large datasets

## 🆚 Comparison with Sentence Transformers

| Feature | OpenAI FAISS HNSW | Sentence Transformers FAISS |
|---------|-------------------|----------------------------|
| **Model** | text-embedding-3-large | all-MiniLM-L6-v2 |
| **Dimensions** | 3072 | 384 |
| **Accuracy** | High (approximate) | Good |
| **Speed** | API dependent | Local (faster) |
| **Cost** | Pay per use | Free |
| **Setup** | Requires API key | No API needed |

## 🚨 Troubleshooting

### Common Issues

1. **API Key Error**: Make sure your OpenAI API key is set in `.env`
2. **Rate Limits**: The system includes built-in rate limiting
3. **Index Not Found**: Run `python build_index.py` first
4. **Memory Issues**: Use smaller batch sizes for large documents

### Getting Help

- Check OpenAI API status: https://status.openai.com/
- Review API documentation: https://platform.openai.com/docs/api-reference/embeddings
- Monitor API usage: https://platform.openai.com/usage

## 📈 Future Enhancements

- [ ] Support for more embedding models
- [ ] Query expansion and reranking
- [ ] Multi-language support
- [ ] Real-time index updates
- [ ] HNSW parameter optimization

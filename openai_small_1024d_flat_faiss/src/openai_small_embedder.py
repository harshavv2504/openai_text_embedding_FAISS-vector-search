"""
OpenAI Small Embedding Generator
Handles OpenAI text-embedding-3-small model with customizable dimensions.
Optimized for cost-effectiveness while maintaining good performance.
"""

from openai import OpenAI
import numpy as np
from typing import List, Optional
import os
from dotenv import load_dotenv
import time

# Load environment variables
load_dotenv()

class OpenAISmallEmbedder:
    """Generates embeddings using OpenAI's text-embedding-3-small model."""
    
    def __init__(self, dimensions: int = 1536, api_key: Optional[str] = None):
        """
        Initialize the OpenAI Small Embedder.
        
        Args:
            dimensions: Embedding dimensions (256, 512, 1024, or 1536)
            api_key: OpenAI API key (if not provided, will use OPENAI_API_KEY env var)
        """
        # Validate dimensions
        valid_dimensions = [256, 512, 1024, 1536]
        if dimensions not in valid_dimensions:
            raise ValueError(f"Dimensions must be one of {valid_dimensions}, got {dimensions}")
        
        self.dimensions = dimensions
        self.model_name = "text-embedding-3-small"
        
        # Set up OpenAI client (v2.0+ format)
        if api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
            self.client = OpenAI(api_key=api_key)
        
        print(f"✅ OpenAI Small Embedder initialized with {self.model_name} ({self.dimensions} dimensions)")
        print(f"💰 Cost: $0.00002 per 1K tokens (5x cheaper than ada-002)")
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text."""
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
        Get embeddings for multiple texts with batching.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts per API call (max 2048 for OpenAI)
        """
        print(f"🔄 Generating embeddings for {len(texts)} texts using {self.model_name}...")
        print(f"📊 Dimensions: {self.dimensions}, Batch size: {batch_size}")
        
        all_embeddings = []
        total_tokens = 0
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            print(f"Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}...")
            
            try:
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=batch,
                    dimensions=self.dimensions
                )
                
                # Extract embeddings
                batch_embeddings = [np.array(item.embedding, dtype=np.float32) 
                                  for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
                # Track token usage
                total_tokens += response.usage.total_tokens
                
                # Small delay to respect rate limits
                time.sleep(0.1)
                
            except Exception as e:
                print(f"❌ Error in batch {i//batch_size + 1}: {e}")
                raise
        
        # Calculate cost
        cost = (total_tokens / 1000) * 0.00002  # $0.00002 per 1K tokens
        print(f"✅ Generated {len(all_embeddings)} embeddings")
        print(f"📊 Total tokens: {total_tokens:,}")
        print(f"💰 Estimated cost: ${cost:.6f}")
        
        return np.array(all_embeddings)
    
    def get_embedding_dimensions(self) -> int:
        """Get the dimension size of the embedding model."""
        return self.dimensions
    
    def normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length for better similarity search."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms
    
    def get_model_info(self) -> dict:
        """Get information about the model."""
        return {
            'model_name': self.model_name,
            'dimensions': self.dimensions,
            'max_tokens': 8192,
            'cost_per_1k_tokens': 0.00002,
            'performance': {
                'MIRACL': '44.0%',
                'MTEB': '62.3%'
            },
            'advantages': [
                '5x cheaper than ada-002',
                'Customizable dimensions',
                'Same token limit as large model',
                'Excellent cost-performance ratio'
            ]
        }

# Convenience functions for different dimension configurations
def create_small_embedder(dimensions: int = 1536) -> OpenAISmallEmbedder:
    """Create a small embedder with specified dimensions."""
    return OpenAISmallEmbedder(dimensions=dimensions)

def create_ultra_fast_embedder() -> OpenAISmallEmbedder:
    """Create embedder optimized for speed (256 dimensions)."""
    return OpenAISmallEmbedder(dimensions=256)

def create_balanced_embedder() -> OpenAISmallEmbedder:
    """Create embedder with balanced performance (1024 dimensions)."""
    return OpenAISmallEmbedder(dimensions=1024)

def create_high_quality_embedder() -> OpenAISmallEmbedder:
    """Create embedder with highest quality for small model (1536 dimensions)."""
    return OpenAISmallEmbedder(dimensions=1536)

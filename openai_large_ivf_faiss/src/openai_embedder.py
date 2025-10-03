"""
OpenAI Embedding Generator
Handles OpenAI API calls for generating embeddings using text-embedding-3-large model.
"""

import openai
import numpy as np
import time
from typing import List, Dict
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class OpenAIEmbedder:
    """Generates embeddings using OpenAI's text-embedding-3-large model."""
    
    def __init__(self, model_name: str = "text-embedding-3-large"):
        self.model_name = model_name
        self.api_key = os.getenv('OPENAI_API_KEY')
        
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set. Please set your OpenAI API key.")
        
        # Initialize OpenAI client
        self.client = openai.OpenAI(api_key=self.api_key)
        
        # Model dimensions
        self.dimensions = 3072 if "large" in model_name else 1536
        
        print(f"✅ OpenAI Embedder initialized with {model_name} ({self.dimensions} dimensions)")
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text."""
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model_name
            )
            return np.array(response.data[0].embedding, dtype=np.float32)
        except Exception as e:
            print(f"Error generating embedding: {e}")
            raise
    
    def get_embeddings_batch(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """Get embeddings for multiple texts with batching and rate limiting."""
        embeddings = []
        total_texts = len(texts)
        
        print(f"Generating embeddings for {total_texts} texts...")
        
        for i in range(0, total_texts, batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total_texts + batch_size - 1) // batch_size
            
            print(f"Processing batch {batch_num}/{total_batches} ({len(batch)} texts)")
            
            try:
                response = self.client.embeddings.create(
                    input=batch,
                    model=self.model_name
                )
                
                # Extract embeddings from response
                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)
                
                # Rate limiting - OpenAI allows 3000 requests per minute
                if batch_num < total_batches:
                    time.sleep(0.1)  # Small delay between batches
                    
            except Exception as e:
                print(f"Error in batch {batch_num}: {e}")
                raise
        
        return np.array(embeddings, dtype=np.float32)
    
    def normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length for better similarity search."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / norms
    
    def get_embedding_dimensions(self) -> int:
        """Get the dimension size of the embedding model."""
        return self.dimensions

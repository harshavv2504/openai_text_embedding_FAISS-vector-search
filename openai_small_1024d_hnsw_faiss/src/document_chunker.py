"""
Document Chunker for OpenAI Small Embeddings
Handles document preprocessing and chunking for the small embedding model.
"""

import re
from typing import List, Dict

class DocumentChunker:
    """Handles document chunking for OpenAI small embeddings."""
    
    def __init__(self):
        pass
    
    def chunk_main_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the main document into sections.
        
        Args:
            file_path: Path to the main document
            
        Returns:
            List of chunks with metadata
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        chunks = []
        current_section = "Introduction"
        current_content = ""
        section_counter = 1
        
        lines = content.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Check if this line is a header (short line ending with colon)
            if len(line) < 100 and line.endswith(':') and not line.startswith('Q:'):
                # Save previous section if it has content
                if current_content.strip():
                    chunks.append({
                        'text': current_content.strip(),
                        'section': current_section,
                        'document_type': 'MAIN',
                        'chunk_id': len(chunks)
                    })
                
                # Start new section
                current_section = f"Section_{section_counter}"
                section_counter += 1
                current_content = line + "\n"
            else:
                # Add to current section
                current_content += line + "\n"
        
        # Add the last section
        if current_content.strip():
            chunks.append({
                'text': current_content.strip(),
                'section': current_section,
                'document_type': 'MAIN',
                'chunk_id': len(chunks)
            })
        
        print(f"✅ Main document chunked into {len(chunks)} sections")
        return chunks
    
    def chunk_faq_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the FAQ document into Q&A pairs.
        
        Args:
            file_path: Path to the FAQ document
            
        Returns:
            List of Q&A chunks with metadata
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        chunks = []
        lines = content.split('\n')
        current_qa = ""
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                if current_qa.strip():
                    # End of a Q&A pair
                    chunks.append({
                        'text': current_qa.strip(),
                        'section': 'FAQ',
                        'document_type': 'FAQ',
                        'chunk_id': len(chunks)
                    })
                    current_qa = ""
                continue
            
            # Add line to current Q&A
            current_qa += line + "\n"
        
        # Add the last Q&A if exists
        if current_qa.strip():
            chunks.append({
                'text': current_qa.strip(),
                'section': 'FAQ',
                'document_type': 'FAQ',
                'chunk_id': len(chunks)
            })
        
        print(f"✅ FAQ document chunked into {len(chunks)} Q&A pairs")
        return chunks
    
    def get_chunk_stats(self, chunks: List[Dict[str, str]]) -> Dict:
        """Get statistics about the chunks."""
        if not chunks:
            return {}
        
        text_lengths = [len(chunk['text']) for chunk in chunks]
        word_counts = [len(chunk['text'].split()) for chunk in chunks]
        
        return {
            'total_chunks': len(chunks),
            'avg_char_length': sum(text_lengths) / len(text_lengths),
            'max_char_length': max(text_lengths),
            'min_char_length': min(text_lengths),
            'avg_word_count': sum(word_counts) / len(word_counts),
            'max_word_count': max(word_counts),
            'min_word_count': min(word_counts),
            'document_types': list(set(chunk['document_type'] for chunk in chunks))
        }

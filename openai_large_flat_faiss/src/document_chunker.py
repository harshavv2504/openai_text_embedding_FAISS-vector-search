"""
Document Chunker for OpenAI FAISS System
Handles chunking of different document types with specialized strategies.
"""

import re
from typing import List, Dict

class DocumentChunker:
    """Handles chunking of documents for OpenAI embeddings."""
    
    def __init__(self):
        self.chunk_id_counter = 0
    
    def chunk_main_document(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
        """Chunk the main company document by sections with larger chunks."""
        # Split by sections (headers ending with colon)
        sections = []
        current_section = ""
        
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            # Check if this is a header (ends with colon AND is short, or is all caps)
            is_header = False
            if line.endswith(':'):
                # Only treat as header if it's short (likely a section title)
                if len(line) < 50:
                    is_header = True
            elif line.isupper() and len(line) < 50:
                is_header = True
            
            if is_header:
                if current_section.strip():
                    sections.append(current_section.strip())
                current_section = line + " "
            else:
                current_section += line + " "
        
        # Add the last section
        if current_section.strip():
            sections.append(current_section.strip())
        
        chunks = []
        
        for i, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue
                
            # If section is too long, split it into larger chunks
            if len(section) > chunk_size:
                # Split by sentences but keep more content together
                sentences = re.split(r'[.!?]+', section)
                current_chunk = ""
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    
                    # Add sentence to current chunk
                    if current_chunk:
                        current_chunk += ". " + sentence
                    else:
                        current_chunk = sentence
                    
                    # Only create new chunk when we have substantial content
                    if len(current_chunk) > chunk_size:
                        chunks.append({
                            'text': current_chunk.strip(),
                            'chunk_id': self._get_next_chunk_id(),
                            'section': f'Section_{i+1}',
                            'document_type': 'main'
                        })
                        current_chunk = ""
                
                # Add the last chunk if it has content
                if current_chunk.strip():
                    chunks.append({
                        'text': current_chunk.strip(),
                        'chunk_id': self._get_next_chunk_id(),
                        'section': f'Section_{i+1}',
                        'document_type': 'main'
                    })
            else:
                # Section is small enough, use as is
                chunks.append({
                    'text': section,
                    'chunk_id': self._get_next_chunk_id(),
                    'section': f'Section_{i+1}',
                    'document_type': 'main'
                })
        
        return chunks

    def chunk_faq_document(self, text: str) -> List[Dict]:
        """Chunk FAQ document by Q&A pairs - each Q&A becomes one chunk."""
        chunks = []
        current_question = ""
        current_answer = ""
        
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
            
            # Check if this is a question
            if line.startswith('Q:'):
                # Save previous Q&A if exists
                if current_question and current_answer:
                    qa_text = f"Q: {current_question}\nA: {current_answer}"
                    chunks.append({
                        'text': qa_text.strip(),
                        'chunk_id': self._get_next_chunk_id(),
                        'section': 'FAQ',
                        'document_type': 'faq',
                        'question': current_question,
                        'answer': current_answer
                    })
                
                # Start new Q&A
                current_question = line[2:].strip()  # Remove 'Q:' prefix
                current_answer = ""
                
            elif line.startswith('A:'):
                # This is an answer
                current_answer = line[2:].strip()  # Remove 'A:' prefix
                
            elif current_answer:
                # Continuation of answer
                current_answer += " " + line
        
        # Add the last Q&A pair
        if current_question and current_answer:
            qa_text = f"Q: {current_question}\nA: {current_answer}"
            chunks.append({
                'text': qa_text.strip(),
                'chunk_id': self._get_next_chunk_id(),
                'section': 'FAQ',
                'document_type': 'faq',
                'question': current_question,
                'answer': current_answer
            })
        
        return chunks
    
    def _get_next_chunk_id(self) -> int:
        """Get the next chunk ID."""
        self.chunk_id_counter += 1
        return self.chunk_id_counter

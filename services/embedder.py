import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("video_to_knowledge.embedder")

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the sentence-transformer model.
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def chunk_transcript(self, transcript_segments: list[dict], max_tokens: int = 400) -> list[dict]:
        """
        Chunk transcript segments into larger blocks of approximately max_tokens.
        For simplicity in this step, we'll group segments by character count as a proxy for tokens.
        (400 tokens is roughly 1500-2000 characters).
        """
        chunks = []
        current_chunk_text = ""
        current_start_time = 0.0
        
        # Simple heuristic: 4 characters per token
        max_chars = max_tokens * 4

        for segment in transcript_segments:
            text = segment["text"]
            start = segment["start"]
            
            if not current_chunk_text:
                current_start_time = start

            if len(current_chunk_text) + len(text) < max_chars:
                current_chunk_text += " " + text
            else:
                # Save previous chunk
                chunks.append({
                    "text": current_chunk_text.strip(),
                    "start": current_start_time,
                    "end": segment["end"]
                })
                # Start new chunk
                current_chunk_text = text
                current_start_time = start
        
        # Add final chunk
        if current_chunk_text:
            chunks.append({
                "text": current_chunk_text.strip(),
                "start": current_start_time,
                "end": transcript_segments[-1]["end"] if transcript_segments else 0
            })
            
        logger.info(f"Chunked transcript into {len(chunks)} blocks")
        return chunks

    def embed(self, text: str | list[str]):
        """
        Generate embeddings for text.
        """
        return self.model.encode(text)

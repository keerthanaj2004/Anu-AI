import chromadb
from chromadb.config import Settings
import logging
from pathlib import Path

logger = logging.getLogger("video_to_knowledge.vector_store")

class VectorStore:
    def __init__(self, db_path: str = "db"):
        """
        Initialize persistent ChromaDB client.
        """
        self.db_path = Path(db_path)
        self.db_path.mkdir(exist_ok=True)
        
        logger.info(f"Initializing ChromaDB at {self.db_path}")
        self.client = chromadb.PersistentClient(path=str(self.db_path))
        
        # Create or get the collection
        self.collection_name = "video_transcripts"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def clear_all_memory(self):
        """
        Delete and recreate the collection to clear all stored vectors.
        """
        logger.info(f"Clearing all memory from collection: {self.collection_name}")
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info("Successfully cleared and recreated collection.")
            return True
        except Exception as e:
            logger.error(f"Error clearing memory: {e}")
            return False

    def add_chunks(self, video_id: str, filename: str, chunks: list[dict], embeddings: list):
        """
        Add chunks and their embeddings to the vector store.
        """
        ids = [f"{video_id}_{i}" for i in range(len(chunks))]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "video_id": video_id,
                "filename": filename,
                "start_time": c["start"],
                "end_time": c["end"]
            } for c in chunks
        ]

        
        logger.info(f"Adding {len(chunks)} chunks to vector store for video {video_id}")
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
            documents=documents,
            metadatas=metadatas
        )
        logger.info("Successfully stored embeddings in ChromaDB")

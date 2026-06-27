from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import logging
import os
import pickle

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", vectorstore_path: str = "vectorstore"):
        self.model = SentenceTransformer(model_name)
        self.vectorstore_path = vectorstore_path
        self.index = None
        self.documents = []
        self.sources = []
        os.makedirs(vectorstore_path, exist_ok=True)
    
    def add_documents(self, chunks: List[Tuple[str, str]]) -> None:
        """Add document chunks to the vector store."""
        try:
            texts = [chunk[0] for chunk in chunks]
            sources = [chunk[1] for chunk in chunks]
            
            # Generate embeddings
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            
            # Create FAISS index if not exists
            if self.index is None:
                dimension = embeddings.shape[1]
                self.index = faiss.IndexFlatL2(dimension)
            
            # Add embeddings to index
            self.index.add(embeddings.astype(np.float32))
            
            # Store documents and sources
            self.documents.extend(texts)
            self.sources.extend(sources)
            
            logger.info(f"Added {len(chunks)} chunks to vector store")
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def search(self, query: str, k: int = 5) -> List[Tuple[str, str, float]]:
        """Search for relevant documents."""
        if self.index is None or len(self.documents) == 0:
            logger.warning("Vector store is empty")
            return []
        
        try:
            # Encode query
            query_embedding = self.model.encode([query], convert_to_numpy=True)
            
            # Search
            distances, indices = self.index.search(query_embedding.astype(np.float32), k)
            
            # Return results with sources
            results = []
            for idx, distance in zip(indices[0], distances[0]):
                if idx < len(self.documents):
                    results.append((
                        self.documents[idx],
                        self.sources[idx],
                        float(distance)
                    ))
            
            logger.info(f"Found {len(results)} relevant documents for query")
            return results
        except Exception as e:
            logger.error(f"Error searching: {e}")
            raise
    
    def save(self) -> None:
        """Save the vector store to disk."""
        try:
            if self.index is not None:
                faiss.write_index(self.index, os.path.join(self.vectorstore_path, "index.faiss"))
                with open(os.path.join(self.vectorstore_path, "metadata.pkl"), "wb") as f:
                    pickle.dump({
                        "documents": self.documents,
                        "sources": self.sources
                    }, f)
            logger.info("Vector store saved")
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")
            raise
    
    def load(self) -> None:
        """Load the vector store from disk."""
        try:
            index_path = os.path.join(self.vectorstore_path, "index.faiss")
            metadata_path = os.path.join(self.vectorstore_path, "metadata.pkl")
            
            if os.path.exists(index_path) and os.path.exists(metadata_path):
                self.index = faiss.read_index(index_path)
                with open(metadata_path, "rb") as f:
                    metadata = pickle.load(f)
                    self.documents = metadata["documents"]
                    self.sources = metadata["sources"]
                logger.info("Vector store loaded")
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")

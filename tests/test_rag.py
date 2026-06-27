import pytest
import os
from rag.document_processor import DocumentProcessor
from rag.vector_store import VectorStore

def test_document_processor_initialization():
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    assert processor.chunk_size == 500
    assert processor.chunk_overlap == 50

def test_text_splitting():
    processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
    text = "This is a long text that should be split into multiple chunks for processing in the RAG system."
    chunks = processor.split_text_into_chunks(text)
    assert len(chunks) > 0
    assert isinstance(chunks[0], str)

def test_vector_store_initialization():
    # Use a small model for testing
    vs = VectorStore(model_name="paraphrase-MiniLM-L3-v2", vectorstore_path="test_vectorstore")
    assert vs.index is None
    assert len(vs.documents) == 0

def test_vector_store_add_and_search():
    vs = VectorStore(model_name="paraphrase-MiniLM-L3-v2", vectorstore_path="test_vectorstore")
    chunks = [("This is a test document about AI.", "doc1.pdf"), 
              ("Python is a popular programming language.", "doc2.pdf")]
    vs.add_documents(chunks)
    
    assert vs.index is not None
    assert len(vs.documents) == 2
    
    results = vs.search("What is AI?", k=1)
    assert len(results) == 1
    assert "AI" in results[0][0]
    assert results[0][1] == "doc1.pdf"

# Clean up test vectorstore after tests
@pytest.fixture(scope="session", autouse=True)
def cleanup():
    yield
    import shutil
    if os.path.exists("test_vectorstore"):
        shutil.rmtree("test_vectorstore")

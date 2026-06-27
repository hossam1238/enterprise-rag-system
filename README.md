# Enterprise RAG Question Answering System

## Project Overview
This project is a production-quality **Retrieval-Augmented Generation (RAG)** application. It allows users to upload PDF documents, index their content using advanced embeddings, and ask questions that are answered by a Large Language Model (LLM) based on the retrieved context.

## Architecture
The system follows a modular RAG architecture:
1.  **Document Processor**: Extracts text from PDFs and splits it into semantic chunks.
2.  **Embeddings Engine**: Converts text chunks into dense vector representations using `sentence-transformers`.
3.  **Vector Database**: Stores and performs similarity searches using **FAISS**.
4.  **RAG Chain**: Orchestrates the retrieval of relevant chunks and the generation of answers using **LangChain** and **OpenAI**.
5.  **User Interface**: A clean, interactive dashboard built with **Streamlit**.

## RAG Pipeline
- **Text Splitting**: `RecursiveCharacterTextSplitter` with configurable chunk size and overlap.
- **Embeddings**: `all-MiniLM-L6-v2` for efficient and accurate vector representation.
- **Retrieval**: Euclidean distance similarity search via FAISS.
- **Generation**: Context-aware prompt engineering with source attribution.

## Project Structure
```
enterprise-rag-system/
├── app/
│   └── streamlit_app.py     # Streamlit UI
├── rag/
│   ├── __init__.py          # Package exports
│   ├── document_processor.py # PDF processing logic
│   ├── vector_store.py      # FAISS & Embeddings logic
│   └── rag_chain.py         # LLM orchestration
├── vectorstore/             # Persistent vector storage
├── tests/                   # Unit tests
├── requirements.txt         # Dependencies
└── README.md                # Documentation
```

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/enterprise-rag-system.git
   cd enterprise-rag-system
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up your OpenAI API Key:
   Create a `.env` file or export it:
   ```bash
   export OPENAI_API_KEY='your-api-key-here'
   ```

## Usage
Run the Streamlit application:
```bash
streamlit run app/streamlit_app.py
```

## Future Improvements
- Support for more file formats (DOCX, TXT, Markdown).
- Integration with cloud vector databases (Pinecone, Weaviate).
- Support for local LLMs (Llama 2, Mistral) via Ollama.
- Advanced RAG techniques like Re-ranking and Query Expansion.

## License
MIT License

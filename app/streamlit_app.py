import streamlit as st
import os
import tempfile
from pathlib import Path
from rag import DocumentProcessor, VectorStore, RAGChain

# Page configuration
st.set_page_config(
    page_title="Enterprise RAG System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Enterprise RAG Question Answering System")
st.markdown("Upload PDF documents and ask questions about their content.")

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
    st.session_state.processor = DocumentProcessor()
    st.session_state.rag_chain = None

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    k_results = st.slider("Number of retrieved documents", 1, 10, 5)
    
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        st.session_state.rag_chain = RAGChain(st.session_state.vector_store, api_key)

# Main content area
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True
    )
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            if st.button(f"Process: {uploaded_file.name}"):
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        # Save temporary file
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.getbuffer())
                            tmp_path = tmp.name
                        
                        # Process PDF
                        chunks = st.session_state.processor.process_pdf(tmp_path)
                        st.session_state.vector_store.add_documents(chunks)
                        st.session_state.vector_store.save()
                        
                        # Clean up
                        os.unlink(tmp_path)
                        
                        st.success(f"✅ Processed {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"Error processing file: {e}")

with col2:
    st.subheader("❓ Ask Questions")
    
    if st.session_state.rag_chain is None:
        st.warning("⚠️ Please enter your OpenAI API Key in the sidebar to enable questions.")
    else:
        question = st.text_area("Enter your question:", height=100)
        
        if st.button("🔍 Search & Answer", use_container_width=True):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Generating answer..."):
                    try:
                        answer, sources = st.session_state.rag_chain.answer_question(
                            question,
                            k=k_results
                        )
                        
                        st.subheader("Answer:")
                        st.write(answer)
                        
                        if sources:
                            st.subheader("📖 Sources:")
                            for source_file, snippet in sources:
                                with st.expander(f"From: {Path(source_file).name}"):
                                    st.write(snippet[:200] + "...")
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")

# Footer
st.markdown("---")
st.markdown("Built with LangChain, FAISS, and Streamlit")

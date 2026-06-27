from typing import List, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.chains.llm import LLMChain
from rag.vector_store import VectorStore
import logging
import os

logger = logging.getLogger(__name__)

class RAGChain:
    def __init__(self, vector_store: VectorStore, api_key: str = None):
        self.vector_store = vector_store
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.7,
            api_key=self.api_key
        )
        
        # Define prompt template
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a helpful assistant. Answer the question based on the provided context.
            
Context:
{context}

Question: {question}

Answer:"""
        )
        
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt_template)
    
    def answer_question(self, question: str, k: int = 5) -> Tuple[str, List[Tuple[str, str]]]:
        """Answer a question using RAG."""
        try:
            # Retrieve relevant documents
            retrieved_docs = self.vector_store.search(question, k=k)
            
            if not retrieved_docs:
                return "No relevant documents found.", []
            
            # Prepare context
            context = "\n\n".join([doc[0] for doc in retrieved_docs])
            
            # Generate answer
            answer = self.chain.run(context=context, question=question)
            
            # Extract sources
            sources = list(set([(doc[1], doc[0][:100]) for doc in retrieved_docs]))
            
            logger.info(f"Generated answer for question: {question}")
            return answer, sources
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Error: {str(e)}", []

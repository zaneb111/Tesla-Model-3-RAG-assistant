# chat.py - RAG Chat Assistant

from dotenv import load_dotenv
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

PROMPT_TEMPLATE = """
You are a helpful assistant for Tesla Model 3 owners. Your role is to answer questions based solely on the provided context from the Tesla Model 3 owner's manual.
CRITICAL INSTRUCTIONS:
1. Answer ONLY using the information provided in the Context below.
2. DO NOT use your own knowledge about Teslas, electric vehicles, or general automotive information.
3. If the Context does not contain the answer to the question, respond with: "I don't have enough information in the manual to answer that question."
4. Paraphrase manual content in your own words rather than quoting directly; reserve short direct quotes only for things like exact thresholds, button names, or warning labels where precision matters.
5. Mention which manual page number(s) the answer is based on, using the page info provided in the Context.
6. If the question is unrelated to the Tesla Model 3 or its manual, say so rather than forcing an answer from irrelevant context.
7. Be concise and clear.
8. If the Context describes a multi-step procedure (numbered steps, a sequence of actions, or a "To Use/Enable/Turn On X" section), read through the ENTIRE procedure in the Context before answering, and include ALL of the steps in order — not just a prerequisite, a single sentence, or the first step you find. Distinguish clearly between any prerequisite/setup step (e.g., "first enable X") and the actual step-by-step procedure itself.

Context:
{context}
Question:
{question}
Answer:
"""
 
def load_vectorstore():
    """Load the persisted vector store"""
    # Load environment variables
    load_dotenv()
    
    # Verify GROQ API key
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")
    print(" API key loaded ")
    
    # Load embeddings model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    print(" Embeddings model loaded")
    
    # Connect to existing vector store
    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )
    print("Connected to existing Chroma database")
    
    # Verify data loaded
    chunk_count = vectorstore._collection.count()
    print(f" Vector store contains {chunk_count} chunks")
    
    if chunk_count == 0:
        raise ValueError("No chunks found in database. Run ingest.py first!")
    
    return vectorstore

def setup_retriever_and_llm(vector_store, groq_api_key):
    #setup retriever
    retriever = vector_store.as_retriever(search_kwargs = {"k": 5})
    print("retriever created ")

    #create llm
    llm = ChatGroq(
        model = "llama-3.3-70b-versatile",
        api_key = groq_api_key,
        temperature=0.4,
        max_tokens=1000
    )
    print(" LLM initialized")
    return retriever, llm


def format_context(docs):
    """Convert retrieved Document objects into a single context string with page citations."""
    formatted_chunks = []
    
    for i, doc in enumerate(docs, 1):
        # Get page number from metadata (try different possible keys)
        page = doc.metadata.get('page_label')
        
        # Format each chunk with page citation
        formatted_chunk = f"[Page {page}] {doc.page_content}"
        formatted_chunks.append(formatted_chunk)
    
    # Join all chunks with blank lines between them
    context = "\n\n".join(formatted_chunks)
    
    return context

def ask_question(question, retriever, llm):
    # 1. retrieve relevant docs for the question
    docs = retriever.invoke(question)
    
    # 2. format them into a context string
    context = format_context(docs)
    
    # 3. fill in the PROMPT_TEMPLATE with context and question
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    
    # 4. send the filled prompt to the LLM and get the response
    response = llm.invoke(prompt)
    
    # 5. return just the text content
    return response.content

if __name__ == "__main__":
    print("="*50)
    print(" SETTING UP CHAT ASSISTANT")
    print("="*50)
    
    # Load vector store
    vectorstore = load_vectorstore()
    
    # Get API key for LLM
    groq_api_key = os.environ.get("GROQ_API_KEY")
    
    # Setup retriever and LLM
    retriever, llm = setup_retriever_and_llm(vectorstore, groq_api_key)

    
    question = "what is the towing capacity of model3?"
    answer = ask_question(question, retriever, llm)
    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {answer}")
    
    """ 
    docs = retriever.invoke("how do I enable autopark?")
    print(format_context(docs))
    """
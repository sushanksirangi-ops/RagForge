import os
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

VECTOR_STORE_DIR = "faiss_index"

def get_embeddings():
    """Returns the Google GenAI embeddings model."""
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")

def build_vectorstore(chunks):
    """Embeds the chunks and saves them to a local FAISS index."""
    if not chunks:
        print("No content could be extracted to build the vector store.")
        return None
        
    print(f"\nExtracted {len(chunks)} chunks. Building vector store...")
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    vectorstore.save_local(VECTOR_STORE_DIR)
    print("Vector store created and saved successfully!\n")
    return vectorstore

def load_existing_vectorstore():
    """Loads a previously saved FAISS index."""
    if os.path.exists(VECTOR_STORE_DIR):
        return FAISS.load_local(VECTOR_STORE_DIR, get_embeddings(), allow_dangerous_deserialization=True)
    return None

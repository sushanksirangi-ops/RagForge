import os
import time
from dotenv import load_dotenv

from ingestion import extract_chunks
from vectorstore import build_vectorstore, load_existing_vectorstore, VECTOR_STORE_DIR
from generation import setup_chat_chain

load_dotenv()

def initialize_system():
    if os.path.exists(VECTOR_STORE_DIR):
        print(f"Found existing vector store at '{VECTOR_STORE_DIR}'.")
        choice = input("Do you want to use it instead of loading new PDFs? (y/n): ").strip().lower()
        if choice == 'y':
            return load_existing_vectorstore()
            
    pdf_path = input("\nEnter the path to a PDF file or a directory containing PDFs (e.g., test.pdf): ").strip()
    chunks = extract_chunks(pdf_path)
    if not chunks:
        print("No PDF files found or no content extracted!")
        return None
        
    return build_vectorstore(chunks)

def chat_loop(vectorstore):
    print("\n" + "="*50)
    print("🤖 Research Assistant Ready!")
    print("Type 'exit' or 'quit' to stop.")
    print("="*50)
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    chain = setup_chat_chain(retriever)
    
    while True:
        query = input("\n📝 You: ").strip()
        if query.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
        if not query:
            continue
            
        print("⏳ Thinking...")
        start_time = time.time()
        
        try:
            docs = retriever.invoke(query)
            if not docs:
                print("🤖 Assistant: No relevant context found in the documents.")
                continue
                
            response = chain.invoke(query)
            
            print(f"\n🤖 Assistant:\n{response}")
            print("\n" + "-" * 30)
            print("Sources utilized:")
            seen = set()
            for doc in docs:
                source = doc.metadata.get("source_name", "Unknown")
                page = doc.metadata.get("page_number", "Unknown")
                key = f"{source}_{page}"
                if key not in seen:
                    seen.add(key)
                    print(f"- {source} (Page {page})")
            print(f"⏱️  Latency: {time.time() - start_time:.2f}s")
            
        except Exception as e:
            print(f"\n❌ Error generating response: {e}")

if __name__ == "__main__":
    if not os.environ.get("GOOGLE_API_KEY"):
        print("⚠️  WARNING: GOOGLE_API_KEY environment variable not set.")
        print("Please make sure it's exported in your terminal or added to a .env file.")
        
    vs = initialize_system()
    if vs:
        chat_loop(vs)
    else:
        print("Exiting application.")

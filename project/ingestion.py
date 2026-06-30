import os
from glob import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_chunks(pdf_path: str):
    """Loads PDFs from a path and returns chunked documents."""
    pdf_files = []
    if os.path.isfile(pdf_path) and pdf_path.lower().endswith(".pdf"):
        pdf_files.append(pdf_path)
    elif os.path.isdir(pdf_path):
        pdf_files = glob(os.path.join(pdf_path, "*.pdf"))
    
    if not pdf_files:
        return []
        
    print(f"\nFound {len(pdf_files)} PDF(s). Processing...")
    
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
    for file in pdf_files:
        print(f"  Loading {os.path.basename(file)}...")
        try:
            loader = PyPDFLoader(file)
            docs = loader.load()
            
            chunks = text_splitter.split_documents(docs)
            for chunk in chunks:
                chunk.metadata["source_name"] = os.path.basename(file)
                chunk.metadata["page_number"] = chunk.metadata.get("page", 0) + 1
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"  Error processing {file}: {e}")
            
    return all_chunks

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

RAG_PROMPT_TEMPLATE = """
You are an expert research assistant. Answer the user's question based ONLY on the provided context documents.
If you cannot answer the question from the context, say "I cannot answer this based on the provided documents."

For every claim you make, you MUST cite the source document name and page number.
Format your citations clearly at the end of your answer in a "Sources:" section.

Context:
{context}

Question:
{question}

Answer:
"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

def format_docs(docs):
    """Formats retrieved chunks into a single string for the prompt."""
    return "\n\n".join(f"Document: {doc.metadata.get('source_name', 'Unknown')} (Page {doc.metadata.get('page_number', 'Unknown')})\nContent: {doc.page_content}" for doc in docs)

def setup_chat_chain(retriever):
    """Creates the LangChain pipeline for generating an answer."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain

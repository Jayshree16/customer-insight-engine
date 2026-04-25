import os
import pandas as pd
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter

def build_vectorstore(input_path, persist_directory):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # We want to embed the combined text, and keep other columns as metadata
    loader = DataFrameLoader(df, page_content_column="combined_text")
    documents = loader.load()
    
    print(f"Loaded {len(documents)} documents. Splitting text...")
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")
    
    # Initialize embeddings
    print("Initializing embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Build Chroma DB
    print(f"Building Chroma vector store at {persist_directory}...")
    # Clear out old db if exists
    if os.path.exists(persist_directory):
        print("Existing vector store found, it will be updated/overwritten if using same directory.")
        
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    # Persist the db to disk
    vectordb.persist()
    print("Vector store successfully built and persisted!")

if __name__ == "__main__":
    input_file = os.path.join("data", "processed", "cleaned_reviews.csv")
    db_directory = os.path.join("data", "vectorstore")
    
    if not os.path.exists(input_file):
        print(f"Error: Could not find {input_file}. Please run cleaning_pipeline.py first.")
    else:
        build_vectorstore(input_file, db_directory)

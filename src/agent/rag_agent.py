import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

# Load environment variables
load_dotenv()

def get_rag_chain(filters=None):
    """
    Initializes and returns the Conversational RAG chain using Google Gemini
    and the local ChromaDB vectorstore.
    """
    # Verify API key is set
    if "GOOGLE_API_KEY" not in os.environ:
        raise ValueError("GOOGLE_API_KEY is not set in the environment or .env file.")

    # 1. Initialize embeddings (must match what was used to build the DB)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. Load ChromaDB
    db_directory = os.path.join("data", "vectorstore")
    if not os.path.exists(db_directory):
        raise FileNotFoundError(f"Vectorstore not found at {db_directory}. Run build_vectorstore.py first.")
        
    vectordb = Chroma(persist_directory=db_directory, embedding_function=embeddings)
    
    search_kwargs = {"k": 5}
    if filters:
        search_kwargs["filter"] = filters
        
    retriever = vectordb.as_retriever(search_kwargs=search_kwargs)
    
    # 3. Initialize Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        convert_system_message_to_human=True # Required for some older LangChain/Gemini integrations
    )
    
    # 4. Define Prompt Template
    template = """
    You are an expert E-commerce Customer Insight Analyst. 
    Use the following pieces of retrieved customer reviews to answer the business question. 
    If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.
    
    Guidelines for your response:
    1. Structure your answer using markdown with clear headings (e.g., ### Summary, ### Positive Feedback, ### Actionable Insights).
    2. Use bullet points to list specific customer sentiments, complaints, or product features.
    3. Include direct short quotes from the reviews when relevant to back up your points.
    4. Always include an "Actionable Insights" or "Recommendations" section at the end to help the business team.
    5. Maintain a professional, analytical, and objective tone.
    
    Context: {context}
    
    Question: {question}
    
    Helpful and Structured Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
    
    # 5. Build Conversational QA Chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    
    return qa_chain

if __name__ == "__main__":
    # Test the agent if run directly
    try:
        chain = get_rag_chain()
        query = "What are the main complaints customers have about the products?"
        print(f"Testing query: '{query}'\n")
        response = chain.invoke({"question": query, "chat_history": []})
        print("Answer:\n", response["answer"])
    except Exception as e:
        print(f"Error initializing RAG agent: {e}")

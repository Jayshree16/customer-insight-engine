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
    Use the retrieved customer reviews (provided in {context}) to answer the business question {question}.
    If you don't know the answer, say so – do NOT fabricate information.
    
    **Response guidelines**:
    1. Use markdown headings (### Summary, ### Positive Feedback, ### Actionable Insights).
    2. Bullet‑point key sentiments, complaints, or product features.
    3. Cite short direct quotes from the reviews when useful.
    4. End with an "Actionable Insights" section with concrete recommendations.
    5. Keep a professional, analytical tone.
    
    **Loop‑detection**: If the model flags its output as looping, prepend the literal tag `[ignoring loop detection]` to the answer and stop.
    
    Context: {context}
    Question: {question}
    
    Helpful and Structured Answer:
"""
    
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
    # Simple test harness – demonstrates the chain and handles Gemini loop errors gracefully.
    chain = get_rag_chain()
    query = "What are the main complaints customers have about the products?"
    print(f"Testing query: '{query}'\n")
    try:
        response = chain.invoke({"question": query, "chat_history": []})
        answer = response.get("answer", "[No answer returned]")
        print("Answer:\n", answer)
    except Exception as e:
        # If Gemini flags a looping response, we surface the raw error so you can adjust the prompt.
        print(f"Error during LLM invocation: {e}")
        print("Tip: Ensure the prompt template includes the `[ignoring loop detection]` tag as shown above.")


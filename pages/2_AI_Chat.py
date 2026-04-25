import streamlit as st
import sys
import os

# Ensure the src directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.agent.rag_agent import get_rag_chain

st.set_page_config(page_title="AI Chat - Customer Insight Engine", page_icon="💬")

st.title("💬 Chat with your Customer Data")

st.markdown("""
Ask questions about customer feedback, common complaints, or trends. 
The AI will search the review database to provide an accurate answer.
""")

with st.expander("💡 Not sure what to ask? Here are some ideas:"):
    st.markdown("""
    **General Sentiments**
    - What is the overall customer sentiment regarding our services?
    - What are the top 3 most common complaints?
    - Summarize the positive feedback we receive most frequently.

    **Product & Experience Specific**
    - How do customers feel about the delivery times?
    - Are there any recurring issues with product quality or counterfeit items?
    - What do customers say about our customer support and refund process?

    **Strategic & Actionable**
    - Based on the 1-star reviews, what should we prioritize fixing immediately?
    - What actionable recommendations can you provide to improve customer retention?
    """)

st.sidebar.header("🔍 Metadata Filters")
st.sidebar.markdown("Filter the database before asking a question to get more precise answers.")
selected_sentiment = st.sidebar.selectbox("Sentiment", ["All", "Positive", "Negative", "Neutral"])
selected_rating = st.sidebar.selectbox("Rating", ["All", "1", "2", "3", "4", "5"])

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({"role": "assistant", "content": "Hello! I am your AI Customer Insight Assistant. Ask me anything about the product reviews."})

# Initialize RAG Chain (Cached based on filter selections)
@st.cache_resource
def load_chain(sentiment_filter, rating_filter):
    filters = {}
    if sentiment_filter != "All":
        filters["sentiment_label"] = sentiment_filter.lower()
    if rating_filter != "All":
        filters["rating"] = float(rating_filter)
        
    chroma_filter = None
    if len(filters) > 1:
        chroma_filter = {"$and": [{k: v} for k, v in filters.items()]}
    elif len(filters) == 1:
        chroma_filter = filters
        
    try:
        return get_rag_chain(filters=chroma_filter)
    except Exception as e:
        st.error(f"Failed to load AI Agent: {e}")
        return None

chain = load_chain(selected_sentiment, selected_rating)

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("E.g. What are the main complaints about the Headphones?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        if chain:
            try:
                with st.spinner("Thinking..."):
                    # Build chat history for memory
                    chat_history = []
                    # Skip the first greeting message and the last prompt
                    history_messages = st.session_state.messages[1:-1]
                    for i in range(0, len(history_messages), 2):
                        if i + 1 < len(history_messages):
                            chat_history.append((history_messages[i]["content"], history_messages[i+1]["content"]))
                            
                    response = chain.invoke({
                        "question": prompt,
                        "chat_history": chat_history
                    })
                    answer = response["answer"]
                    
                    # You could also display sources here if desired
                    # sources = response["source_documents"]
                    
                    message_placeholder.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {e}"
                message_placeholder.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        else:
            error_msg = "Agent not loaded. Have you built the vectorstore and set your API key?"
            message_placeholder.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})

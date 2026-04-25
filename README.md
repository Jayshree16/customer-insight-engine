# Customer Insight Engine 🚀

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-FF4B4B)
![LangChain](https://img.shields.io/badge/LangChain-Enabled-green)
![Gemini](https://img.shields.io/badge/Gemini-AI-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorStore-purple)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)

An enterprise-grade Data Analytics and Agentic AI platform designed for e-commerce teams.

## 📖 Overview
E-commerce businesses often struggle to derive actionable insights from thousands of product reviews quickly. The **Customer Insight Engine** solves this problem by combining classical Exploratory Data Analysis (EDA), Natural Language Processing (NLP) sentiment analysis, and an advanced **Retrieval-Augmented Generation (RAG)** AI chatbot.

With this tool, executives can visualize trends and immediately chat with their raw data to uncover the *why* behind customer satisfaction and churn.

---

## ✨ Key Features & Capabilities

### 🧠 Advanced Conversational AI
- **Conversational Memory:** Powered by LangChain and Google Gemini, the AI remembers context throughout the chat session, allowing for natural follow-up questions.
- **Metadata Filtering:** Users can pre-filter the vector database by **Star Rating** and **Sentiment** via the sidebar, forcing the AI to strictly read subsets of data for hyper-precise answers.
- **Actionable Business Insights:** The agent is prompt-engineered to always conclude with strategic, actionable recommendations based on the retrieved context.

### 📊 Comprehensive Analytics Dashboard
- **Time-Series Sentiment Tracking:** Automatically parses temporal data to graph month-over-month trends in customer satisfaction.
- **NLP Word Clouds:** Automatically extracts and visualizes the most frequent terms from positive and negative reviews.
- **Interactive Visualizations:** Built with Plotly to display rating distributions, sentiment scores, and review length correlations.

### ⚙️ Robust Data Pipeline
- **Automated Cleaning:** Handles missing values and extracts precise datatypes from raw Kaggle datasets (e.g., 20,000+ Amazon reviews).
- **VADER Sentiment:** Calculates baseline polarity scores before feeding data into the vector database.
- **ChromaDB Integration:** Fast, local, and persistent vector storage using `all-MiniLM-L6-v2` embeddings.

---

## 🛠️ Architecture
1. `scripts/data_preparation/cleaning_pipeline.py`: Ingests and cleans the raw CSV data, applying NLP logic.
2. `scripts/analysis/eda_sentiment.py`: Generates Plotly HTML charts, Word Clouds, and Time-Series graphs.
3. `scripts/rag/build_vectorstore.py`: Chunks the data and embeds it into the local Chroma database.
4. `src/agent/rag_agent.py`: Houses the LangChain agent, memory initialization, and Gemini API connection.
5. `app.py`: The entry point for the Multi-Page Streamlit Dashboard.

---

## 🚀 Quick Start (Local Setup)

### 1. Prerequisites
- Python 3.10+
- Google Gemini API Key

### 2. Installation
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory and add your API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 4. Run the Pipeline
Process the data and build the vector database:
```bash
python scripts/data_preparation/cleaning_pipeline.py
python scripts/analysis/eda_sentiment.py
python scripts/rag/build_vectorstore.py
```

### 5. Launch the Dashboard
```bash
streamlit run app.py
```

---

## 🐳 Docker Deployment
This project is fully containerized and ready for cloud deployment (e.g., Render, AWS, Streamlit Community Cloud).

To build and run via Docker:
```bash
# Build the image
docker build -t customer-insight-engine .

# Run the container (pass your API key)
docker run -p 8501:8501 -e GOOGLE_API_KEY=your_key_here customer-insight-engine
```

The app will be live at `http://localhost:8501`.

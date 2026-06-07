# 🛍️ Virtual Fashion Advisor (RAG-based)

A sophisticated product discovery system that uses **Natural Language Processing (NLP)** and **Vector Search** to help users find the perfect apparel. Instead of simple keyword matching, this system understands context, style, and intent using a two-stage retrieval and reranking pipeline.

## 🚀 Features

-   **Semantic Search:** Find items using natural language descriptions (e.g., "something for a summer wedding" or "warm gear for trekking").
-   **Bi-Encoder Retrieval:** Uses `all-MiniLM-L6-v2` for fast, efficient vector search across thousands of items.
-   **Cross-Encoder Reranking:** Employs `BAAI/bge-reranker-base` to precisely score the top candidates, ensuring the most relevant results appear first.
-   **Multi-Vector Schema:** Each product is indexed by both its name and an enriched descriptive template for better recall.
-   **Streamlit Interface:** A clean, chat-like UI for an interactive shopping experience.

## 🖼️ Screenshots

### Successful Retrieval
When the system finds relevant products, it displays them with their rerank score and details:
![Found Items](found.png)

### No Results Found
If the query doesn't match any items (e.g., searching for something not in the catalog), the system gracefully handles it:
![Not Found Items](not_found.png)

## 📁 Project Structure

-   `app.py`: The main Streamlit application. Handles the UI, search logic, and reranking.
-   `requirements.txt`: Python dependencies.
-   `data/`:
    -   `styles.csv`: The primary dataset containing product metadata (Kaggle Fashion Product Images).
    -   `clothes_catalog.json`: A smaller, curated Spanish catalog used for testing.
    -   `images/`: Local directory containing product images (mapped by product ID).
    -   `vector_db/`: Pre-built LanceDB vector store, included in the repository.

## 🛠️ Installation & Setup

### 1. Clone the repository and install dependencies
```powershell
# It is recommended to use a virtual environment
python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Launch the App
The vector database is already included in the repository — no ingestion step needed.
```powershell
streamlit run app.py
```

## 🧠 How it Works

1.  **Retrieval (Stage 1 - `app.py`):**
    -   The user enters a query.
    -   The query is embedded and a **Cosine Similarity** search is performed against the pre-built vector database to find the top 10 candidates.

2.  **Reranking (Stage 2 - `app.py`):**
    -   The top candidates are passed to a **Cross-Encoder**.
    -   The Cross-Encoder evaluates the specific relationship between the user's query and the product's enriched description.
    -   Items are re-sorted based on this high-precision score (rerank score), and the best matches (threshold > 0.01) are displayed.

## 📦 Dependencies

-   `streamlit`: UI Framework.
-   `lancedb`: Serverless vector database.
-   `sentence-transformers`: For Bi-Encoder and Cross-Encoder models.
-   `pandas`: Data manipulation.
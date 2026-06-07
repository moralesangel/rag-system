import os
import pandas as pd
import streamlit as st
import lancedb
from sentence_transformers import SentenceTransformer, CrossEncoder

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Fashion RAG Assistant", page_icon="🛍️", layout="centered")

# ==========================================
# 2. RESOURCE LOADING LOGIC (CACHED)
# ==========================================
@st.cache_resource
def load_rag_resources():
    """
    Loads embedding/reranking models and the vector database once into memory.
    """
    db_dir = os.path.join("data", "vector_db")
    table_name = "clothing_store"
    
    # 1. Embedding Model (Bi-Encoder)
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    
    # 2. Reranker Model (Lightweight, ultra-precise Cross-Encoder)
    # This model directly computes a semantic relevance score between query and context
    reranker = CrossEncoder("BAAI/bge-reranker-base")
    
    # 3. LanceDB Connection
    db = lancedb.connect(db_dir)
    table = db.open_table(table_name)
    
    return encoder, reranker, table

# Initialize system resources
try:
    encoder, reranker, table = load_rag_resources()
    resources_ready = True
except Exception as e:
    st.error(f"Error initializing system resources: {e}")
    resources_ready = False

# ==========================================
# 3. USER INTERFACE DESIGN
# ==========================================
st.title("🛍️ Virtual Fashion Advisor")
st.subheader("Find the perfect outfit using natural language")
st.write("Tell me what you are looking for (e.g., *'lightweight trousers for a summer evening dinner'* or *'something warm for freezing weather'*)")

if not resources_ready:
    st.error("Could not connect to the vector database. Did you run the ingestion pipeline script first?")
    st.stop()

# Initialize chat session history if it does not exist
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your personalized fashion assistant. What kind of apparel are you looking for today?"}
    ]

# Render persistent message history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# ==========================================
# 4. ADVANCED SEARCH ENGINE: MULTI-VECTOR + RERANKING
# ==========================================
if user_query := st.chat_input("What style or item are you looking for today?"):
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reranking items with AI..."):
            
            # 1. RETRIEVAL PHASE: Query LanceDB for the top 10 vector candidates
            query_vector = list(encoder.encode(user_query))
            raw_results = table.search(query_vector).limit(10).to_pandas()
            
            if raw_results.empty:
                results = pd.DataFrame()
            else:
                # Deduplicate records originating from the multi-vector schema (keep the closest LanceDB match by product ID)
                candidates = raw_results.sort_values("_distance").drop_duplicates(subset=["id"]).copy()
                
                # 2. RERANKING PHASE: Re-score candidates using the Cross-Encoder
                # Build paired inputs [Query, Target Text Context] for cross-attention evaluation
                # We append the product name to the enriched text description to provide full structural context
                pairs = [[user_query, f"Item: {row['name']}. Description: {row['text']}"] for _, row in candidates.iterrows()]
                
                # Cross-Encoder evaluates pairs (higher scores imply stronger relevance; outputs are typically unconstrained logits)
                scores = reranker.predict(pairs)
                candidates["rerank_score"] = scores
                
                # Sort all candidates based on semantic relevance scores in descending order
                candidates_sorted = candidates.sort_values("rerank_score", ascending=False)
                
                # Apply a dynamic relevance threshold slice
                # A threshold setting between -0.5 and 0.01 filters out unaligned cross-attention matches cleanly
                rerank_threshold = 0.01
                filtered_results = candidates_sorted[candidates_sorted["rerank_score"] >= rerank_threshold]
                
                # Extract the top matching records up to a hard limit of 3 items
                results = filtered_results.head(3)
            
            # 3. UI RENDERING AND DISPATCH (HIGH-DENSITY LAYOUT)
            if results.empty:
                response = f"I'm sorry, I couldn't find any relevant apparel matching '{user_query}'."
                st.write(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            else:
                st.write("Optimized search results:")
                
                for idx, row in results.iterrows():
                    formatted_score = round(float(row["rerank_score"]), 4)
                    base_vector_distance = round(float(row["_distance"]), 4)
                    
                    # Using a thin divider instead of a heavy border container to save vertical space
                    st.markdown("---")
                    
                    # Tighten the column ratio (85% text, 15% image) to make rows significantly narrower
                    col_text, col_image = st.columns([0.85, 0.15])
                    
                    with col_text:
                        # Reduced heading size from H3 to H4/H5 equivalent using clean Markdown inline HTML
                        st.markdown(f"**{row['name']}** <span style='font-size:12px; color:gray;'>({row['category']})</span> — **{row['price']} €**", unsafe_allow_html=True)
                        st.markdown(f"<p style='font-size:13px; margin-top:-5px; margin-bottom:2px; font-style:italic;'>{row['text']}</p>", unsafe_allow_html=True)
                        
                        # Compact, small-font metrics string
                        st.markdown(f"<span style='font-size:11px; color:gray;'>🤖 Score: <code>{formatted_score}</code> | 📏 Distance: <code>{base_vector_distance}</code></span>", unsafe_allow_html=True)
                    
                    with col_image:
                        # Render image with a forced structural width constraint to keep the column tightly aligned
                        st.image(row["image_url"], use_column_width=True)
                
                st.markdown("---") # Closing boundary line
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": "Reranked results successfully generated and rendered."
                })
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from google import genai
from google.genai import types

# 1. Page Configuration
st.set_page_config(page_title="Enterprise Technical PDF & Tender AI", page_icon="📄", layout="wide")
st.title("📄 Enterprise Technical Spec & Tender RAG Assistant")
st.caption("Upload any Technical Specification, SOP, or Tender PDF and ask grounded questions with exact Page Citations.")

# 2. Cache Embedding Model (Taaki app fast chale aur baar-baar reload na ho)
@st.cache_resource
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

embed_model = load_embedder()

# 3. Sidebar: Smart API Key (Auto-hide if Secrets configured) & PDF Upload
with st.sidebar:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = ""

    # Sirf tabhi API Key box dikhayein jab Secrets mein key na ho (e.g., local testing)
    if not api_key:
        st.header("⚙️ Configuration")
        api_key = st.text_input("Google Gemini API Key", type="password", placeholder="AIzaSy...")
        st.divider()

    st.header("📂 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF Document", type=["pdf"])
    st.info("💡 Tip: Upload any Tender, Contract, or Technical Spec PDF and ask questions in English or Hindi.")

# 4. PDF Processing & FAISS Indexing Function
def process_pdf(file):
    reader = PdfReader(file)
    chunks = []
    metadata = []
    chunk_size = 800
    overlap = 150
    
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text:
            continue
        clean_text = " ".join(text.split())
        start = 0
        while start < len(clean_text):
            end = start + chunk_size
            chunk = clean_text[start:end]
            chunks.append(chunk)
            metadata.append({"page": page_num, "text": chunk})
            start += (chunk_size - overlap)
            
    embeddings = embed_model.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings, dtype='float32'))
    
    return index, metadata, len(reader.pages), len(chunks)

# Process uploaded PDF only once per file
if uploaded_file is not None:
    if "current_file" not in st.session_state or st.session_state.current_file != uploaded_file.name:
        with st.spinner("Indexing PDF into Vector Database..."):
            index, metadata, num_pages, num_chunks = process_pdf(uploaded_file)
            st.session_state.index = index
            st.session_state.metadata = metadata
            st.session_state.current_file = uploaded_file.name
            st.session_state.messages = []  # Nayi file par chat reset
        st.sidebar.success(f"✅ Indexed {num_pages} pages ({num_chunks} chunks)!")

# 5. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Purani chat history display karein
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("🔍 View Exact Source Excerpts & Page Numbers"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}:** {src['text']}")

# User ka naya sawaal
if prompt := st.chat_input("Ask a question about your PDF (e.g., What is the EMD amount and payment terms?)"):
    if not api_key:
        st.error("⚠️ Please enter your Google Gemini API Key in the left sidebar first.")
    elif "index" not in st.session_state:
        st.warning("⚠️ Please upload a PDF document in the left sidebar first.")
    else:
        # User message show & save karein
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        # Retrieval + Generation
        with st.chat_message("assistant"):
            with st.spinner("Searching document & generating grounded answer..."):
                q_vec = embed_model.encode([prompt])
                distances, indices = st.session_state.index.search(np.array(q_vec, dtype='float32'), k=4)
                
                retrieved_sources = [st.session_state.metadata[idx] for idx in indices[0]]
                context_block = "\n\n".join([f"[Page {s['page']}]: {s['text']}" for s in retrieved_sources])
                
                system_instruction = """You are an expert Enterprise Technical & Procurement AI Assistant.
Answer strictly using ONLY the provided document context.
- Always cite exact Page Number(s) in your answer.
- Use clear bullet points for clauses, numbers, and specifications.
                try:
                    client = genai.Client(api_key=api_key.strip())
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=f"Context:\n{context_block}\n\nQuestion: {prompt}",
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.1,
                        )
                    )
                    answer_text = response.text
                except Exception as e:
                    st.error(f"⚠️ Gemini Error: {str(e)}")
                    st.stop()
                with st.expander("🔍 View Exact Source Excerpts & Page Numbers"):
                    for src in retrieved_sources:
                        st.markdown(f"**Page {src['page']}:** {src['text']}")
                        
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "sources": retrieved_sources
                })

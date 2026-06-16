import streamlit as st
import os
from groq import Groq
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# Import komponen resmi LangChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load Environment Variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("Waduh! API Key Groq belum disetting di file .env")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)

@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_model = get_embedding_model()

# ==============================================================================
# 🎨 KONFIGURASI HALAMAN (STYLE BAWAAN / NATIVE STREAMLIT)
# ==============================================================================
st.set_page_config(page_title="Hammmz AI", page_icon="✨", layout="centered")

# Inisialisasi Session States
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "file_processed" not in st.session_state:
    st.session_state.file_processed = False

# --- 📂 SIDEBAR KIRI: HISTORY PERCAKAPAN ---
with st.sidebar:
    st.title("💬 Riwayat Obrolan")
    user_prompts = [msg["content"] for msg in st.session_state.chat_history if msg["role"] == "user"]
    
    if user_prompts:
        for prompt in reversed(user_prompts[:10]): 
            st.text(f"📝 {prompt}")
    else:
        st.caption("Belum ada riwayat aktif.")

# --- 🏛️ AREA UTAMA ---
if len(st.session_state.chat_history) == 0:
    st.title("✨ Halo Hammmz AI Disini")
    st.subheader("Ada yang bisa saya bantu dengan dokumen Anda hari ini?")
    st.divider()

# Render riwayat percakapan secara urut ke layar
for message in st.session_state.chat_history:
    avatar_icon = "👤" if message["role"] == "user" else "✨"
    with st.chat_message(message["role"], avatar=avatar_icon):
        st.markdown(message["content"])

# ==============================================================================
# 🎛️ AREA INPUT & DOKUMEN (KOMPONEN ORIGINAL)
# ==============================================================================

# File uploader diletakkan secara rapi menggunakan komponen asli di atas chat input
files_input = st.file_uploader(
    "Unggah dokumen Anda (PDF / TXT)", 
    type=["pdf", "txt"], 
    accept_multiple_files=True
)

# Pemrosesan otomatis berkas RAG saat file dimasukkan
if files_input and not st.session_state.file_processed:
    teks_gabungan = ""
    with st.spinner("Sedang membaca dan memproses dokumen..."):
        for uploaded_file in files_input:
            if uploaded_file.name.endswith('.pdf'):
                pdf_reader = PdfReader(uploaded_file)
                for page in pdf_reader.pages:
                    teks_gabungan += page.extract_text() or ""
            else:
                teks_gabungan += uploaded_file.read().decode("utf-8") + "\n"
    
    if teks_gabungan.strip():
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        chunks = text_splitter.create_documents([teks_gabungan])
        st.session_state.vector_db = Chroma.from_documents(documents=chunks, embedding=embedding_model)
        st.session_state.file_processed = True
        st.success("Pangkalan data aktif! Berhasil mengenali berkas Anda.")
        st.rerun()

# Reset data jika user menghapus file dari uploader
if not files_input and st.session_state.file_processed:
    st.session_state.vector_db = None
    st.session_state.file_processed = False
    st.rerun()

# Input utama chat text field bawaan Streamlit
user_query = st.chat_input("Tanyakan sesuatu tentang dokumen Anda...")

# ==============================================================================
# 🧠 CORE PROCESSING PIPELINE LOGIC
# ==============================================================================
if user_query:
    if st.session_state.vector_db is None:
        st.warning("Silakan unggah dokumen terlebih dahulu sebelum mengajukan pertanyaan.")
    else:
        # Simpan pertanyaan user ke memori
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)
        
        # Kontekstualisasi Query
        query_untuk_pencarian = user_query
        if len(st.session_state.chat_history) > 1:
            riwayat_teks = "".join([f"{msg['role']}: {msg['content']}\n" for msg in st.session_state.chat_history[-5:-1]])
            prompt_konteks = f"Contextualize this query based on chat history. Return ONLY the standalone Indonesian query.\n\nHISTORY:\n{riwayat_teks}\n\nNEW QUERY:\n{user_query}"
            try:
                res_konteks = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt_konteks}],
                    temperature=0.0
                )
                query_untuk_pencarian = res_konteks.choices[0].message.content.strip()
            except Exception:
                query_untuk_pencarian = user_query

        # Cari dokumen relevan
        docs_terkait = st.session_state.vector_db.similarity_search(query_untuk_pencarian, k=3)
        konteks_terfilter = "\n---\n".join([doc.page_content for doc in docs_terkait])

        # Jalankan response assistant streaming
        with st.chat_message("assistant", avatar="✨"):
            message_placeholder = st.empty()
            full_response = ""
            
            system_prompt = f"""
            Kamu adalah asisten AI cerdas. Jawab pertanyaan berdasarkan KONTEKS RELEVAN berikut.
            Jika tidak ada di dokumen, katakan secara jujur bahwa informasi tidak tersedia pada dokumen.
            
            KONTEKS:
            {konteks_terfilter}
            """
            
            payload_messages = [{"role": "system", "content": system_prompt}]
            for msg in st.session_state.chat_history[:-1]:
                payload_messages.append({"role": msg["role"], "content": msg["content"]})
            payload_messages.append({"role": "user", "content": user_query})
            
            try:
                st_stream = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=payload_messages,
                    temperature=0.3,
                    stream=True 
                )
                
                for chunk in st_stream:
                    if chunk.choices[0].delta.content is not None:
                        full_response += chunk.choices[0].delta.content
                        message_placeholder.markdown(full_response + "▌")
                
                message_placeholder.markdown(full_response)
                st.session_state.chat_history.append({"role": "assistant", "content": full_response})
                st.rerun()
                
            except Exception as e:
                st.error(f"Koneksi terputus: {e}")
import streamlit as st
from groq import Groq
import os
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()
# 1. Konfigurasi API Groq
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# Fungsi untuk membaca file txt
def baca_dokumen(nama_file):
    if os.path.exists(nama_file):
        with open(nama_file, "r", encoding="utf-8") as f:
            return f.read()
    return "Dokumen tidak ditemukan."

# 2. Pengaturan Tampilan Web (Streamlit)
st.set_page_config(page_title="AI Dokumen Pintar", page_icon="🤖", layout="centered")

st.title("Hammmz AI Dokumen Pintar v1.0")
st.subheader("Portofolio AI Engineer - Jalur Cloud")
st.write("Aplikasi ini membaca data internal secara realtime menggunakan teknik RAG.")

# Membaca dokumen internal
konteks_dokumen = baca_dokumen("data_kuliah.txt")

# Menampilkan isi dokumen di Sidebar (Menu Samping) sebagai bukti ke temenmu
with st.sidebar:
    st.header("📂 Database Dokumen Internal")
    st.info("Isi file `data_kuliah.txt` saat ini:")
    st.text_area(label="", value=konteks_dokumen, height=250, disabled=True)
    st.write("---")
    st.caption("Powered by Groq API & Llama-3.3-70b")

# Inisialisasi riwayat chat di web browser agar tidak hilang saat halaman di-refresh
if "messages" not in st.session_state:
    st.session_state.messages = []

# Menampilkan chat yang sudah ada sebelumnya di layar web
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Logika Menerima Input Chat dari User
if user_query := st.chat_input("Tanyakan sesuatu..."):
    
    # Tampilkan chat user di layar web
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Tampilkan animasi loading saat AI berpikir
    with st.chat_message("assistant"):
        with st.spinner("AI sedang membaca dokumen dan merumuskan jawaban..."):
            
            # --- BAGIAN PALING PENTING (TEKNIK RAG DASAR) ---
            # Kita menggabungkan ISI DOKUMEN ke dalam System Prompt sebelum dikirim ke Groq.
            # Jadi AI dipaksa membaca dokumen ini dulu sebelum menjawab.
            system_prompt = f"""
            Kamu adalah AI Asisten Kampus yang cerdas. 
            Tugasmu adalah menjawab pertanyaan pengguna HANYA berdasarkan dokumen internal yang disediakan di bawah ini.
            Jika jawaban tidak ada di dalam dokumen, katakan secara jujur bahwa informasi tersebut tidak ada di database dokumen internal.
            
            DOKUMEN INTERNAL KAMPUS:
            \"\"\"
            {konteks_dokumen}
            \"\"\"
            
            Jawablah menggunakan Bahasa Indonesia yang ramah, jelas, dan profesional.
            """
            
            # Susun ulang pesan untuk dikirim ke Groq Cloud
            payload_messages = [{"role": "system", "content": system_prompt}]
            # Masukkan riwayat chat sebelumnya agar obrolan nyambung
            for msg in st.session_state.messages:
                payload_messages.append({"role": msg["role"], "content": msg["content"]})
            
            try:
                # Kirim data ke Cloud Groq
                completion = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=payload_messages,
                    temperature=0.3, # Temperature rendah agar AI patuh pada dokumen dan tidak mengada-ada (halusinasi)
                )
                
                ai_response = completion.choices[0].message.content
                st.markdown(ai_response)
                
                # Simpan jawaban AI ke dalam riwayat session browser
                st.session_state.messages.append({"role": "assistant", "content": ai_response})
                
            except Exception as e:
                st.error(f"Terjadi kesalahan koneksi Cloud: {e}")
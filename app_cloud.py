import os
from groq import Groq
from dotenv import load_dotenv

# 1. Inisialisasi Klien Groq dengan API Key kamu
# Load Environment Variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

def main():
    print("--- CHATBOT CLOUD SIAP (Sangat Ringan & Cepat!) ---")
    print("Ketik 'keluar' untuk berhenti.")
    
    # Tempat menyimpan riwayat obrolan agar AI ingat konteks chat sebelumnya
    chat_history = [
        {
            "role": "system",
            "content": "Kamu adalah seorang Mentor Karir IT yang ahli dalam membantu mahasiswa Indonesia mendapatkan kerja remote di luar negeri. Jawab semua pertanyaan pengguna menggunakan Bahasa Indonesia yang santai, mudah dipahami, jujur, dan berikan tips yang praktis. Jangan ragu untuk memberikan contoh nyata, sumber belajar, dan langkah-langkah konkret yang bisa diikuti. Fokus pada memberikan informasi yang berguna dan relevan untuk membantu pengguna mencapai tujuan karir mereka di bidang IT."
        }
    ]
    
    while True:
        user_input = input("\nKamu: ")
        
        if user_input.lower() == 'keluar':
            print("Sampai jumpa!")
            break
            
        # Masukkan input kamu ke dalam riwayat chat
        chat_history.append({"role": "user", "content": user_input})
        
        print("AI sedang berpikir (di Cloud)...")
        
        try:
            # 2. Mengirim data ke Cloud Groq dan meminta jawaban
            # Kita menggunakan model 'llama-3.3-70b-versatile' (Model raksasa yang sangat pintar!)
            completion = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=chat_history,
                temperature=0.7, # Mengatur kreativitas AI (0.0 kaku, 1.0 sangat kreatif)
            )
            
            # Ambil jawaban teks dari respon server
            ai_response = completion.choices[0].message.content
            
            print(f"\nAI: {ai_response}")
            
            # Masukkan jawaban AI ke riwayat agar obrolan terus menyambung
            chat_history.append({"role": "assistant", "content": ai_response})
            
        except Exception as e:
            print(f"Waduh, ada error: {e}")

if __name__ == "__main__":
    main()
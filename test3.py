import sys
import queue
import threading
import time
import json
import numpy as np
import sounddevice as sd
import soundfile as sf
import requests  # <--- THƯ VIỆN MỚI
from vieneu import Vieneu

# --- CẤU HÌNH API LLM ---
LLM_API_URL = "https://lashaun-colouristic-nonsententiously.ngrok-free.dev/chat"

# --- CẤU HÌNH TTS BUFFER ---
INITIAL_BUFFER = 6    # Số đoạn chờ ban đầu
MIN_BUFFER = 3        # Số đoạn tối thiểu cần duy trì
SAMPLE_RATE = 24000

# ==========================================
# PHẦN 1: KHỞI TẠO (CHỈ CHẠY 1 LẦN)
# ==========================================
print("⏳ Đang tải model vào RAM... (Vui lòng chờ)")
tts = Vieneu(backbone_repo="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf") 
print("✅ Model TTS đã sẵn sàng!")

# Cấu hình giọng mẫu
ref_audio_path = "example_ngoc_huyen.wav"
ref_text_content = "tác phâm dự thi đảm bảo tính khoa học tím đạm tính chiến đấu tính định hướng"

print(f"🔄 Đang mã hóa mẫu giọng từ: {ref_audio_path}")
try:
    ref_codes = tts.encode_reference(ref_audio_path)
    print("✅ Đã mã hóa xong giọng mẫu!")
except Exception as e:
    print(f"❌ Lỗi đọc file mẫu: {e}")
    sys.exit(1)

# ==========================================
# PHẦN 2: VÒNG LẶP CHÍNH (CHAT VỚI LLM)
# ==========================================
while True:
    try:
        print("\n" + "="*40)
        user_question = input("🗣️  Bạn hỏi gì LLM? (hoặc 'exit' để thoát): ").strip()
        
        if user_question.lower() in ['exit', 'quit', 'thoat']:
            print("👋 Tạm biệt!")
            break
        
        if not user_question:
            continue

        # --- BƯỚC GỌI API LLM ---
        print(f"🤖 Đang gửi câu hỏi lên LLM...")
        try:
            # Gửi request giống hệt lệnh curl của bạn
            response = requests.post(
                LLM_API_URL, 
                json={"prompt": "Bạn là Robot Kit - trợ lý ảo thân thiện. Trả lời đúng ngôn ngữ người dùng, tự nhiên, ngắn gọn" + user_question},
                headers={"Content-Type": "application/json"},
                timeout=30 # Chờ tối đa 30s
            )
            
            if response.status_code == 200:
                # Lấy text trả về
                # Lưu ý: Nếu API trả về JSON (ví dụ {"response": "text"}), bạn cần sửa dòng này thành:
                # text_to_speak = response.json().get("response", response.text)
                # Hiện tại mình để response.text vì curl của bạn trả về raw text.
                text_to_speak = response.text.strip()
                
                print(f"💬 LLM trả lời: {text_to_speak}")
                
                if not text_to_speak:
                    print("⚠️ LLM trả về rỗng!")
                    continue
            else:
                print(f"❌ Lỗi API: {response.status_code} - {response.text}")
                continue

        except Exception as e:
            print(f"❌ Lỗi kết nối LLM: {e}")
            continue

        # --- BẮT ĐẦU ĐỌC CÂU TRẢ LỜI (TTS) ---
        audio_queue = queue.Queue()
        generation_done = threading.Event()
        
        # --- LUỒNG TẠO ÂM THANH (PRODUCER) ---
        def generator_thread(text, codes, ref_text):
            try:
                stream_generator = tts.infer_stream(
                    text=text,
                    ref_codes=codes,
                    ref_text=ref_text
                )
                for chunk in stream_generator:
                    chunk = chunk.astype(np.float32)
                    if chunk.ndim == 1:
                        chunk = chunk.reshape(-1, 1)
                    audio_queue.put(chunk)
            except Exception as e:
                print(f"❌ Lỗi khi tạo âm thanh: {e}")
            finally:
                generation_done.set()

        # Khởi chạy luồng tạo TTS
        t = threading.Thread(target=generator_thread, args=(text_to_speak, ref_codes, ref_text_content))
        t.start()

        # --- LUỒNG PHÁT (CONSUMER) ---
        with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
            print(f"⏳ Đang xử lý âm thanh & nạp đệm...")
            
            # 1. Chờ nạp buffer ban đầu
            while True:
                if audio_queue.qsize() >= INITIAL_BUFFER or generation_done.is_set():
                    break
                time.sleep(0.1)
            
            print("🎧 Đang đọc câu trả lời...")
            
            # 2. Vòng lặp phát
            while True:
                if audio_queue.empty() and generation_done.is_set():
                    break
                
                # Logic duy trì buffer để không bị ngắt
                while not generation_done.is_set() and audio_queue.qsize() < MIN_BUFFER:
                    time.sleep(0.05)
                
                try:
                    chunk = audio_queue.get(timeout=1.0)
                    stream.write(chunk)
                except queue.Empty:
                    continue
        
        print("✅ Đã đọc xong!")

    except KeyboardInterrupt:
        print("\n🛑 Đã dừng chương trình.")
        break
    except Exception as e:
        print(f"❌ Có lỗi xảy ra: {e}")
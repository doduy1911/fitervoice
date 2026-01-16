import sys
import queue
import threading
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
from datetime import datetime
from vieneu import Vieneu

# --- CẤU HÌNH ---
INITIAL_BUFFER = 6    # Số đoạn chờ ban đầu
MIN_BUFFER = 3        # Số đoạn tối thiểu cần duy trì
SAMPLE_RATE = 24000

# ==========================================
# PHẦN 1: KHỞI TẠO (CHỈ CHẠY 1 LẦN)
# ==========================================
print("⏳ Đang tải model vào RAM... (Vui lòng chờ)")
# Lưu ý: Dùng model q4-gguf để tối ưu tốc độ CPU
tts = Vieneu(backbone_repo="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf") 
print("✅ Model đã sẵn sàng!")

# Cấu hình giọng mẫu (Cố định để không phải load lại)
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
# PHẦN 2: VÒNG LẶP CHÍNH (CHẠY LIÊN TỤC)
# ==========================================
while True:
    try:
        print("\n" + "="*40)
        text_input = input("✍️  Nhập văn bản cần đọc (hoặc 'exit' để thoát): ").strip()
        
        # Kiểm tra thoát
        if text_input.lower() in ['exit', 'quit', 'thoat']:
            print("👋 Tạm biệt!")
            break
        
        if not text_input:
            continue

        # --- CHUẨN BỊ CHO LƯỢT ĐỌC MỚI ---
        audio_queue = queue.Queue()
        generation_done = threading.Event()
        full_audio = []
        
        # --- LUỒNG TẠO ÂM THANH (PRODUCER) ---
        def generator_thread(text, codes, ref_text):
            # print("   🚀 Luồng tạo bắt đầu...")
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
                # print("   🏁 Luồng tạo kết thúc.")

        # Khởi chạy luồng tạo
        t = threading.Thread(target=generator_thread, args=(text_input, ref_codes, ref_text_content))
        t.start()

        # --- LUỒNG PHÁT (CONSUMER) ---
        # Mở loa cho lượt đọc này
        with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
            print(f"⏳ Đang xử lý & nạp đệm...")
            
            # 1. Chờ nạp buffer ban đầu
            while True:
                if audio_queue.qsize() >= INITIAL_BUFFER or generation_done.is_set():
                    break
                time.sleep(0.1)
            
            print("🎧 Đang đọc...")
            
            # 2. Vòng lặp phát
            while True:
                # Nếu hết hàng và thợ đã nghỉ -> Dừng
                if audio_queue.empty() and generation_done.is_set():
                    break
                
                # Logic duy trì buffer: Nếu thợ còn làm mà kho sắp hết -> Chờ chút
                while not generation_done.is_set() and audio_queue.qsize() < MIN_BUFFER:
                    time.sleep(0.05)
                
                try:
                    chunk = audio_queue.get(timeout=1.0)
                    stream.write(chunk)
                    full_audio.extend(chunk.flatten())
                except queue.Empty:
                    continue
        
        # (Tùy chọn) Lưu file lại nếu muốn xem lại
        # filename = f"output_{int(time.time())}.wav"
        # sf.write(filename, np.array(full_audio), SAMPLE_RATE)
        print("✅ Đã đọc xong!")

    except KeyboardInterrupt:
        print("\n🛑 Đã dừng chương trình.")
        break
    except Exception as e:
        print(f"❌ Có lỗi xảy ra: {e}")
from vieneu import Vieneu
import soundfile as sf
import sounddevice as sd
import numpy as np
import queue
import threading
import time

# --- CẤU HÌNH BUFFER ---
INITIAL_BUFFER = 6    # Lúc đầu chờ đủ 6 đoạn mới phát
MIN_BUFFER = 3        # Trong lúc phát, nếu kho còn dưới 3 đoạn thì chờ, chưa phát vội

# 1. Khởi tạo model
tts = Vieneu(backbone_repo="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf") 

text_to_speak = "Trước khi lấy một đoạn ra phát, nó liếc vào kho xem còn hàng không. Nếu thấy kho còn dưới 3 đoạn (MIN_BUFFER) mà thợ sản xuất vẫn đang làm việc, nó sẽ tạm dừng phát một chút để chờ thợ làm thêm hàng bỏ vào. Điều này đảm bảo lúc nào cũng có hàng gối đầu, tiếng không bị giật."
ref_audio_path = "example_ngoc_huyen.wav"
ref_text_content = "tác phâm dự thi đảm bảo tính khoa học tím đạm tính chiến đấu tính định hướng"

print("🔄 Đang mã hóa mẫu giọng...")
ref_codes = tts.encode_reference(ref_audio_path)

# Hàng đợi trung chuyển giữa luồng tạo và luồng phát
audio_queue = queue.Queue()
generation_done = threading.Event() # Cờ báo hiệu đã tạo xong toàn bộ

# --- LUỒNG TẠO ÂM THANH (PRODUCER) ---
def generator_thread():
    print("🚀 Luồng tạo âm thanh bắt đầu chạy ngầm...")
    stream_generator = tts.infer_stream(
        text=text_to_speak,
        ref_codes=ref_codes,
        ref_text=ref_text_content
    )
    
    for chunk in stream_generator:
        # Chuẩn hóa chunk
        chunk = chunk.astype(np.float32)
        if chunk.ndim == 1:
            chunk = chunk.reshape(-1, 1)
        
        # Đẩy vào hàng đợi
        audio_queue.put(chunk)
    
    # Báo hiệu đã xong
    generation_done.set()
    print("🏁 Luồng tạo âm thanh đã hoàn tất!")

# Khởi chạy luồng tạo song song
t = threading.Thread(target=generator_thread)
t.start()

# --- LUỒNG PHÁT ÂM THANH (CONSUMER - MAIN) ---
SAMPLE_RATE = 24000
full_audio = []

# Mở loa
with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
    print(f"⏳ Đang nạp Buffer ban đầu ({INITIAL_BUFFER} đoạn)...")
    
    # Giai đoạn 1: Chờ nạp đủ INITIAL_BUFFER (6 đoạn)
    while True:
        if audio_queue.qsize() >= INITIAL_BUFFER or generation_done.is_set():
            break
        time.sleep(0.1) # Ngủ nhẹ để đỡ tốn CPU trong lúc chờ
        
    print("🎧 Bắt đầu phát!")
    
    # Giai đoạn 2: Vòng lặp phát
    while True:
        # Kiểm tra nếu hết dữ liệu và luồng tạo đã dừng
        if audio_queue.empty() and generation_done.is_set():
            break
        
        # LOGIC DUY TRÌ BUFFER:
        # Nếu chưa tạo xong (generation_done is False) VÀ hàng đợi còn ít hơn MIN_BUFFER (3 đoạn)
        # -> Tạm dừng phát để chờ tích lũy thêm, tránh bị ngắt quãng giữa chừng.
        while not generation_done.is_set() and audio_queue.qsize() < MIN_BUFFER:
            # print("   ⚠️ Buffer yếu, đang chờ tích lũy thêm...") 
            time.sleep(0.05)
        
        try:
            # Lấy 1 đoạn ra khỏi hàng đợi (timeout 1s để tránh treo nếu có lỗi)
            chunk = audio_queue.get(timeout=1.0)
            
            # Phát ra loa
            stream.write(chunk)
            
            # Lưu lại
            full_audio.extend(chunk.flatten())
            
            # In trạng thái kho hàng
            # print(f"   ▶️ Đang phát (Trong kho còn: {audio_queue.qsize()} đoạn)")
            
        except queue.Empty:
            continue

# Lưu file
sf.write("output_threaded.wav", np.array(full_audio), SAMPLE_RATE)
print("✅ Hoàn tất!")
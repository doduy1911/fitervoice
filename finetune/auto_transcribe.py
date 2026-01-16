import os
import csv
import whisper
import warnings

# Tắt cảnh báo không cần thiết
warnings.filterwarnings("ignore")

def transcribe_folder(audio_folder, output_csv, model_size="medium"):
    """
    Hàm duyệt file wav trong thư mục, transcribe và lưu vào CSV.
    
    Args:
        audio_folder: Đường dẫn thư mục chứa file .wav
        output_csv: Đường dẫn file csv kết quả
        model_size: Kích thước model Whisper (tiny, base, small, medium, large)
    """
    
    # 1. Kiểm tra thư mục đầu vào
    if not os.path.exists(audio_folder):
        print(f"❌ Lỗi: Không tìm thấy thư mục '{audio_folder}'")
        return

    # 2. Load model Whisper (tự động dùng GPU nếu có)
    print(f"⏳ Đang tải model Whisper ({model_size})...")
    model = whisper.load_model(model_size)
    print("✅ Đã tải xong model!")

    # 3. Lấy danh sách file wav
    wav_files = [f for f in os.listdir(audio_folder) if f.lower().endswith('.wav')]
    total_files = len(wav_files)
    
    if total_files == 0:
        print("⚠️ Không tìm thấy file .wav nào trong thư mục.")
        return

    print(f"📂 Tìm thấy {total_files} file audio. Bắt đầu xử lý...")

    # 4. Mở file CSV để ghi
    # VieNeu yêu cầu format: filename|text
    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        # Dùng dấu gạch đứng '|' làm ký tự phân cách theo chuẩn VieNeu
        # quoting=csv.QUOTE_NONE để tránh thêm dấu ngoặc kép không cần thiết
        writer = csv.writer(f, delimiter='|', quoting=csv.QUOTE_NONE, escapechar='\\')
        
        for idx, filename in enumerate(wav_files):
            file_path = os.path.join(audio_folder, filename)
            
            try:
                # Transcribe file
                result = model.transcribe(file_path, language="vi") # Chỉ định tiếng Việt
                text = result["text"].strip()
                
                # Ghi vào CSV: tên_file|nội_dung
                # VieNeu chỉ cần tên file, không cần đường dẫn đầy đủ
                f.write(f"{filename}|{text}\n")
                
                print(f"[{idx+1}/{total_files}] ✅ {filename}: {text}")
                
            except Exception as e:
                print(f"[{idx+1}/{total_files}] ❌ Lỗi file {filename}: {e}")

    print(f"\n🎉 Hoàn tất! File kết quả đã lưu tại: {output_csv}")

if __name__ == "__main__":
    # --- CẤU HÌNH ĐƯỜNG DẪN TẠI ĐÂY ---
    
    # Thư mục chứa các file .wav của bạn
    MY_AUDIO_FOLDER = "./dataset/raw_audio" 
    
    # File csv đầu ra (nên đặt thẳng vào folder dataset của VieNeu)
    OUTPUT_FILE = "./dataset/metadata.csv"
    
    # Chọn model: "small" (nhanh), "medium" (chuẩn), "large" (chính xác nhất nhưng nặng)
    # Khuyên dùng "medium" hoặc "large" cho dữ liệu training để ít lỗi chính tả nhất.
    MODEL_TYPE = "medium" 
    
    # Chạy hàm
    transcribe_folder(MY_AUDIO_FOLDER, OUTPUT_FILE, MODEL_TYPE)
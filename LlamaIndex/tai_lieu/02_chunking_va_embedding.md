# Chunking và Embedding trong hệ thống RAG

## 1. Chunking (Chia nhỏ văn bản)
Tài liệu dài không thể đưa nguyên vẹn vào một vector vì dễ làm loãng ngữ nghĩa và vượt quá giới hạn ngữ cảnh (context window). Vì vậy cần chia văn bản thành các đoạn nhỏ gọi là **chunk**.

Hai tham số quan trọng nhất khi chunking (ví dụ với `SentenceSplitter` trong LlamaIndex):
- **`chunk_size` (kích thước đoạn):** Thường chọn từ `256` đến `1024` tokens. Nếu quá nhỏ sẽ thiếu ngữ cảnh; nếu quá lớn sẽ chứa nhiều thông tin nhiễu.
- **`chunk_overlap` (độ chồng lấp):** Số tokens lặp lại giữa cuối chunk trước và đầu chunk sau (thường `10%–20%` của `chunk_size`, ví dụ `50` tokens với `chunk_size=512`). Mục đích là tránh cắt đứt ý giữa hai câu liên tiếp.

## 2. Embedding Model
Embedding Model chuyển một đoạn văn bản thành một vector số thực (ví dụ 1024 chiều) sao cho các câu có **ý nghĩa gần nhau** thì nằm **gần nhau trong không gian vector**.

- Độ gần thường được đo bằng **Cosine Similarity** (từ `-1` đến `1`, càng gần `1` càng giống nhau).
- Với tiếng Việt và đa ngôn ngữ, **`bge-m3`** là một lựa chọn mã nguồn mở rất mạnh, hỗ trợ tốt câu dài và giữ ngữ nghĩa chính xác.
- **Quy tắc bắt buộc:** Model dùng để embed tài liệu lúc Indexing và model dùng để embed câu hỏi lúc Retrieval **phải giống hệt nhau**.

## 3. Lưu trữ Index (`storage`)
Sau khi embed xong, việc lưu index xuống ổ đĩa (`persist_dir="storage"`) giúp các lần truy vấn sau nạp lại ngay lập tức mà không cần đọc lại tài liệu và tính lại vector từ đầu. Khi có tài liệu mới hoặc sửa tài liệu cũ, cần tạo lại index để cập nhật dữ liệu mới.

# Tổng quan về RAG (Retrieval-Augmented Generation)

## 1. RAG là gì?
RAG (Retrieval-Augmented Generation) là kiến trúc kết hợp giữa **truy xuất thông tin (Retrieval)** từ kho tri thức bên ngoài và **sinh câu trả lời (Generation)** bằng mô hình ngôn ngữ lớn (LLM). Thay vì chỉ dựa vào dữ liệu đã được huấn luyện sẵn trong trọng số của mô hình, LLM sẽ đọc các đoạn tài liệu liên quan vừa được tìm thấy để trả lời chính xác hơn.

## 2. Tại sao cần RAG?
LLM thuần túy gặp 3 hạn chế lớn khi đưa vào ứng dụng thực tế:
- **Ảo giác (Hallucination):** Mô hình có thể tự bịa ra thông tin nghe rất thuyết phục nhưng sai sự thật khi không biết câu trả lời.
- **Kiến thức lỗi thời:** Dữ liệu huấn luyện của LLM bị đóng băng tại một thời điểm trong quá khứ, không biết tin tức hoặc tài liệu mới phát sinh.
- **Thiếu dữ liệu nội bộ:** LLM không có quyền truy cập vào tài liệu công ty, ghi chú cá nhân, hợp đồng, hay cơ sở dữ liệu riêng nếu không được cung cấp.

RAG giải quyết cả 3 vấn đề trên mà không cần phải fine-tune lại toàn bộ mô hình (vốn tốn kém và khó cập nhật liên tục).

## 3. Quy trình hoạt động 3 bước của RAG
1. **Indexing (Lập chỉ mục - chạy trước):**
   - Đọc tài liệu gốc (PDF, Markdown, TXT, DOCX...).
   - Chia nhỏ tài liệu thành các đoạn (chunks).
   - Biến mỗi đoạn thành vector số học bằng Embedding Model rồi lưu vào Vector Store.
2. **Retrieval (Truy xuất - khi có câu hỏi):**
   - Biến câu hỏi của người dùng thành vector bằng cùng Embedding Model.
   - Tìm `top_k` đoạn văn bản có độ tương đồng ngữ nghĩa cao nhất với câu hỏi.
3. **Generation (Sinh câu trả lời):**
   - Ghép câu hỏi + các đoạn văn bản vừa tìm được vào prompt.
   - Gửi cho LLM để tổng hợp thành câu trả lời có dẫn nguồn rõ ràng.

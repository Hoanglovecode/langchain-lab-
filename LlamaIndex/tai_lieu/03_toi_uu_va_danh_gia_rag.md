# Tối ưu hóa và Đánh giá hệ thống RAG

## 1. Khi nào RAG trả lời sai?
RAG có thể trả lời kém dù LLM rất mạnh nếu gặp các lỗi ở khâu truy xuất:
- **Retrieval miss:** Câu hỏi dùng từ khóa khác với tài liệu, hoặc `similarity_top_k` quá nhỏ nên bỏ sót đoạn quan trọng.
- **Context nhiễu:** Lấy vào quá nhiều đoạn không liên quan khiến LLM bị phân tâm (hiện tượng *Lost in the Middle*).
- **Thiếu ngữ cảnh:** Chunk bị cắt quá ngắn nên mất chủ ngữ hoặc điều kiện áp dụng.

## 2. Các kỹ thuật tối ưu phổ biến
- **Điều chỉnh `similarity_top_k`:** Thường bắt đầu với `3` đến `5`. Tăng lên nếu câu trả lời cần tổng hợp từ nhiều nguồn.
- **Hybrid Search (Tìm kiếm kết hợp):** Kết hợp tìm kiếm theo ngữ nghĩa (vector search) và tìm kiếm từ khóa chính xác (BM25) — rất hữu ích cho mã lỗi, tên sản phẩm, số hiệu văn bản.
- **Reranking:** Truy xuất rộng (ví dụ `top_k=15`), sau đó dùng một model Reranker (như `bge-reranker-v2-m3`) để chấm điểm lại và chỉ giữ `top 3–4` đoạn sát nhất đưa cho LLM.
- **Metadata Filtering:** Gắn nhãn cho mỗi chunk (tên file, ngày ban hành, phòng ban) để lọc đúng phạm vi trước khi tìm kiếm.

## 3. Bộ 3 chỉ số đánh giá RAG (RAG Triad)
1. **Context Relevance (Độ liên quan ngữ cảnh):** Các đoạn được truy xuất có thực sự liên quan đến câu hỏi không?
2. **Faithfulness / Groundedness (Độ trung thực):** Câu trả lời của LLM có bám sát hoàn toàn vào các đoạn ngữ cảnh được cấp không, hay tự bịa thêm?
3. **Answer Relevance (Độ đúng trọng tâm):** Câu trả lời cuối cùng có giải quyết đúng câu hỏi của người dùng không?

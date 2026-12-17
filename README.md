# Rag-basic

Chatbot RAG đơn giản chạy hoàn toàn local: hỏi đáp trên các file PDF tiếng Việt bằng terminal, dùng 2 model miễn phí của [Ollama](https://ollama.com).

## Cách hoạt động

```
PDF (papers/) → chia chunk → embedding (bge-m3) → FAISS
                                                     ↓
Câu hỏi → tìm 4 chunk gần nhất → prompt + context → qwen2.5:7b → câu trả lời
```

| Thành phần | Công cụ |
|---|---|
| Embedding | `bge-m3` (Ollama) |
| Mô hình chat | `qwen2.5:7b` (Ollama) |
| Vector store | FAISS (cosine) |
| Đọc PDF | PyPDF qua LangChain |
| Chia chunk | `RecursiveCharacterTextSplitter` (1200 ký tự, overlap 200) |

Bot chỉ trả lời dựa trên tài liệu. Nếu không có thông tin, bot trả lời "Tôi không biết dựa trên tài liệu đã được cung cấp."

## Yêu cầu

- Python 3.10 trở lên
- [Ollama](https://ollama.com/download) đã cài và đang chạy (mặc định `http://127.0.0.1:11434`)

## Cài đặt

```bash
# 1. Tải 2 model
ollama pull bge-m3
ollama pull qwen2.5:7b

# 2. Tạo môi trường ảo và cài thư viện
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install langchain-community langchain-ollama langchain-text-splitters langchain-core faiss-cpu pypdf
```

## Sử dụng

1. Đặt các file PDF (có chữ, không phải ảnh scan) vào thư mục `papers/`.
2. Chạy từ thư mục gốc của dự án:

```bash
python chatbot.py
```

3. Gõ câu hỏi tại dấu `Question:`. Gõ `exit` để thoát.

Ví dụ:

```
Question: tiềm năng của AI
Question: đô thị xanh cần gì ngoài việc trồng cây?
```

## Cấu hình

Các tham số nằm ở đầu `chatbot.py` và trong hàm `rag_chatbot()`:

| Tham số | Giá trị mặc định |
|---|---|
| `EMBED_MODEL` | `bge-m3` |
| `CHAT_MODEL` | `qwen2.5:7b` |
| `OLLAMA_URL` | `http://127.0.0.1:11434` |
| `chunk_size` / `chunk_overlap` | 1200 / 200 |
| Số chunk truy xuất (`k`) | 4 |

## Giới hạn

- Index FAISS được tạo lại mỗi lần chạy, nên khởi động chậm hơn khi có nhiều PDF.
- Retriever luôn trả về `k` chunk gần nhất, kể cả khi không liên quan. Việc từ chối câu hỏi ngoài tài liệu phụ thuộc vào prompt, nên model nhỏ có thể trả lời sai.
- Không có bộ nhớ hội thoại: mỗi câu hỏi được xử lý độc lập.
- Chỉ đọc PDF có lớp văn bản. PDF dạng ảnh scan cần OCR trước.
- Chạy trên Linux/macOS cần thư mục tên đúng là `papers` (chữ thường), vì code dùng đường dẫn `./papers`.

## Cấu trúc thư mục

```
Rag-basic/
├── chatbot.py
├── papers/        # các file PDF nguồn
└── README.md
```

# Hands on modul 2.7

## Petunjuk setup
### Setup environment variables
Hands on ini memerlukan setup environment variables. Copy file .env.example pada repository ini, lalu namakan sebagai .env. Kemudian isi:
 - `API_KEY_LLM` dengan API key Gemini yang sudah anda dapatkan sebelumnya.
 - `TAVILY_API_KEY` dengan API key untuk Tavily
 - `SERPER_API_KEY` dengan API key untuk Serper

Jika anda menggunakan uv, environment variable dalam .env bisa langsung dimasukkan saat script dijalankan sesuai cara di bawah.

Jika anda menggunakan pip, anda perlu menginstall library tambahan:
```sh
pip install python-dotenv
```

Lalu anda perlu menambahkan ini di awal setiap script:
```py
from dotenv import load_dotenv
load_dotenv()
```

### Rute 1: Menggunakan uv
Pastikan anda sudah menginstall uv. Silahkan ikuti petunjuk instalasinya pada [link ini](https://docs.astral.sh/uv/getting-started/installation/).

Pertama, buat sebuah environment uv dengan perintah
```sh
uv init
```

Kemudian anda bisa langsung install library yang dibutuhkan:
```sh
uv add openai langchain-openai langchain-google-genai langgraph jinja2 json-repair tavily
```

Untuk menjalankan sebuah script:
```sh
uv run --env-file .env /path/ke/script.py
```
### Rute 2: Menggunakan pip
Pertama, buat sebuah virtual environment  dengan perintah
```sh
python -m venv env # akan membuat virtual environment yang disimpan dalam ./env
```

Kemudian anda perlu mengaktifkan virtual environment yang sudah dibuat.
```sh
# macos/linux
./env/scripts/activate
# windows
./env/Scripts/activate.bat
```

Kemudian anda bisa langsung install library yang dibutuhkan:
```sh
pip install openai langchain-openai langchain-google-genai langgraph jinja2 json-repair tavily
```

Untuk menjalankan sebuah script (pastikan sudah mengaktifkan virtual environment):
```
python /path/ke/script.py
```

## Penjelasan kode yang tersedia
1. [tool_call_openai.py](handson/tool_call_openai.py) - Contoh implementasi dan penggunaan tool dalam format API openai
2. [tool_call_langchain.py](handson/tool_call_langchain.py) - Contoh implementasi dan penggunaan tool dalam langchain
3. [product_reviews_agent.py](handson/product_reviews_agent.py) - Implementasi agen riset review produk dalam Langgraph
4. [Implementasi n8n](handson/n8n) - Implementasi workflow yang disederhanakan dari versi Langgraph dalam n8n. Terdiri dari dua file
    - [n8n_setup.sh](./handson/n8n/n8n_setup.sh) - Shell script untuk menginstall dan menjalanan n8n
    - [n8n_product_review_research_workflow.json](JSON yang menyimpan implementasi workflow, bisa anda import langsung ke n8n untuk load workflownya.)

## Tantangan
- Coba dengan langgraph implementasi chatbot ReAct sederhana untuk melakuan RAG / mencari informasi di internet. Botnya harus terus mencari informasi sampai semua informasi yang dibutuhkan sudah terkumpul (dicek oleh validator) atau batas pencarian tertentu sudah tercapai untuk membuat jawaban.
- Coba implementasi beberapa pola yang diajarkan di modul dalam Langgraph. Misalnya pada implementasi ReAct di atas, tambahkan dulu tahap untuk planning.
    - Pikirkan dengan baik state apa saja yang perlu disimpan

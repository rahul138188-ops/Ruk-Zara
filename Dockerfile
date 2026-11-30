FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RZ_MODELS=/weights RZ_WHISPER_DEVICE=cpu
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt 'https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.36/llama_cpp_python-0.3.36-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl' && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
COPY app app
COPY frontend frontend
COPY scripts scripts
COPY models/manifest.json models/manifest.json
EXPOSE 8765
CMD ["python","-m","uvicorn","app.main:app","--host","0.0.0.0","--port","8765","--ws-max-size","400000","--no-access-log"]

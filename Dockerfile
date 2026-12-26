FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RAG_LLM=extractive
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag_eval ./rag_eval
# The index and the trained reranker are built by `make index` and copied in, so the image
# starts instantly and needs no network at run time.
COPY data/index ./data/index
RUN useradd -m -u 10001 app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "rag_eval.api:app", "--host", "0.0.0.0", "--port", "8000"]

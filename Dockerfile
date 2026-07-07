FROM python:3.11-slim

WORKDIR /app

COPY serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY serving/ .
COPY checkpoints/dpo-qlora/ ../checkpoints/dpo-qlora/

ENV BASE_MODEL=Qwen/Qwen2.5-7B-Instruct
ENV ADAPTER_PATH=../checkpoints/dpo-qlora
ENV LOAD_IN_4BIT=true

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

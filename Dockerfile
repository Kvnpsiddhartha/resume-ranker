FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface

RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY sandbox/requirements.txt ./sandbox/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu \
    && pip install --no-cache-dir -r sandbox/requirements.txt

COPY config ./config
COPY core ./core
COPY sandbox ./sandbox
COPY rank.py ./rank.py
COPY data/job_description.txt ./data/job_description.txt
COPY data/sample_candidates.json ./data/sample_candidates.json

# Download the embedding model during the image build. Runtime then remains offline.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

ENV TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

EXPOSE 7860

CMD ["streamlit", "run", "sandbox/app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]

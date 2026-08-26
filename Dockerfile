FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /workspace

RUN apt-get update \
    && apt-get install --no-install-recommends --yes fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 quantfactorlab

COPY pyproject.toml README.md requirements.txt ./

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt "python-docx>=1.1" "streamlit>=1.50"

COPY src ./src
COPY app ./app
COPY configs ./configs
COPY scripts ./scripts
COPY code.py ./code.py

RUN python -m pip install --no-cache-dir --no-deps . \
    && mkdir -p /workspace/artifacts /workspace/data/demo /workspace/output /tmp/matplotlib \
    && chown -R quantfactorlab:quantfactorlab /workspace /tmp/matplotlib

USER quantfactorlab

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

CMD ["python", "-m", "streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

RUN pip install --no-cache-dir "aiohttp>=3.10,<4.0" && \
    useradd --create-home --uid 10001 warmind

WORKDIR /app
COPY warmind_gateway.py /app/warmind_gateway.py
USER warmind

EXPOSE 4000
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python3", "-c", "import os, urllib.request; p = os.environ.get('WARMIND_PORT', '4000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)"]
ENTRYPOINT ["python3", "/app/warmind_gateway.py"]

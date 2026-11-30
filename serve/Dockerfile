FROM python:3.12-slim

RUN pip install --no-cache-dir "aiohttp>=3.10,<4.0" && \
    useradd --create-home --uid 10001 warmind

WORKDIR /app
COPY warmind_gateway.py /app/warmind_gateway.py
USER warmind

EXPOSE 4000
ENTRYPOINT ["python3", "/app/warmind_gateway.py"]

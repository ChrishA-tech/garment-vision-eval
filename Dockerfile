# Serving image: ONNX Runtime + FastAPI only (no PyTorch). Build after `python -m gve.run` has written models/.
FROM python:3.11-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY gve/__init__.py gve/config.py gve/images.py gve/export.py gve/api.py gve/
COPY models/garment_resnet18.onnx models/garment_resnet18.labels.json models/
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "gve.api:app", "--host", "0.0.0.0", "--port", "8000"]

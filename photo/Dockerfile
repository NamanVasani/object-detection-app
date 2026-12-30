# Build from the repo root after making the model files: python -m photo.export
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.2.6 opencv-python-headless==4.11.0.86 onnxruntime==1.22.1 fastapi==0.128.8 uvicorn==0.39.0
WORKDIR /app
COPY photo/__init__.py photo/engine.py photo/names.py photo/server.py photo/
COPY cctv/__init__.py cctv/objects.py cctv/
COPY photo/web photo/web
COPY photo/models/objects.onnx photo/models/helmet.onnx photo/models/extras.onnx photo/models/look.onnx photo/models/look-text.npy photo/models/
ENV HOST=0.0.0.0 PORT=80 PYTHONUNBUFFERED=1
CMD ["python", "-m", "photo.server"]

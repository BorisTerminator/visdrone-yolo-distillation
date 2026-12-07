FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=20 update \
    && apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=20 install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# This image runs the host-side tests. TPU-MLIR and the camera SDK have separate runtimes.
RUN python -m pip install --no-cache-dir --timeout 30 \
    numpy==2.3.5 onnx==1.17.0 onnxruntime==1.26.0 \
    opencv-python-headless==4.10.0.84 pycocotools==2.0.11 mujoco==3.9.0
# ONNX Runtime's quantization and shape inference APIs import these optional packages.
RUN python -m pip install --no-cache-dir --timeout 30 ml-dtypes==0.5.4 sympy==1.13.1 \
    && python -c 'import onnxruntime.quantization; import onnxruntime.tools.symbolic_shape_infer'

WORKDIR /repo

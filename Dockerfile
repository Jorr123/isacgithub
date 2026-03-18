# UPGRADE: Use a newer image that supports RTX 5090 (PyTorch 2.5+)
FROM nvcr.io/nvidia/pytorch:24.10-py3

# Set working directory
WORKDIR /workspace/openvla

# Install build tools
RUN apt-get update && apt-get install -y git ninja-build libglib2.0-0

# Install Python dependencies
RUN pip install packaging ninja

# CRITICAL CHANGE: We let it compile the LATEST Flash Attention
# because the old version (2.5.5) might not work with the new PyTorch
RUN pip install flash-attn --no-build-isolation

# Install other requirements (Relaxed versions to fit new PyTorch)
# We remove the strict '==' for transformers to avoid conflicts
RUN pip install "transformers>=4.40.1" "timm==0.9.10" "tokenizers>=0.19.1"
RUN pip install "imageio" "opencv-python" "json-numpy" "accelerate"

# Set the default command to bash
CMD ["/bin/bash"]

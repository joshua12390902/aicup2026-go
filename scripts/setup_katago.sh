#!/bin/bash
# Download KataGo v1.18.2 (CUDA 12.1 / cuDNN 9) and the two networks into katago/, then unpack the AppImage
# (containers usually have no FUSE, so the AppImage cannot run directly).
set -euo pipefail
cd "$(dirname "$0")/../katago"
REL=https://github.com/lightvector/KataGo/releases/download
[ -f katago.zip ] || curl -L -o katago.zip "$REL/v1.18.2/katago-v1.18.2-cuda12.1-cudnn9.8.0-linux-x64.zip"
[ -f kata1-b18c384nbt.bin.gz ] || curl -L -o kata1-b18c384nbt.bin.gz \
  "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"
[ -f b18c384nbt-humanv0.bin.gz ] || curl -L -o b18c384nbt-humanv0.bin.gz "$REL/v1.15.0/b18c384nbt-humanv0.bin.gz"
mkdir -p bin
python3 -c "import zipfile; zipfile.ZipFile('katago.zip').extractall('bin')"
chmod +x bin/katago
(cd bin && ./katago --appimage-extract > /dev/null)
PY=${PYTHON:-python}   # the Python environment with torch cu12x; KataGo uses its nvidia/ libraries (cuDNN, cuBLAS)
NV=$($PY -c 'import nvidia; print(list(nvidia.__path__)[0])')
LD_LIBRARY_PATH=bin/squashfs-root/usr/lib:$NV/cudnn/lib:$NV/cublas/lib:$NV/cuda_runtime/lib:$NV/cuda_nvrtc/lib \
  bin/squashfs-root/usr/bin/katago version | head -1

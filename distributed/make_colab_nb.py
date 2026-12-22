import json
from pathlib import Path

cells = [
    "# Persian GPT 100M - Colab worker (averages weights with the laptop every 1000 steps)\n"
    "# Runtime > Change runtime type > T4 GPU, then Runtime > Run all.",
    "from google.colab import drive\ndrive.mount('/content/drive')",
    "D = '/content/drive/MyDrive/persian-gpt'\n"
    "!rm -rf /content/pkg && mkdir -p /content/pkg && cd /content/pkg && unzip -q {D}/colab_pkg.zip\n"
    "!nvidia-smi --query-gpu=name,memory.total --format=csv",
    "# build the same 2B-token data (downloads FineWeb-2 from Hugging Face, ~20-40 min)\n"
    "!cd /content/pkg && python -u kaggle_data.py",
    "import os\n"
    "os.environ.update(SYNC_DIR=D + '/sync', SYNC_NAME='colab', CKPT_DIR=D + '/ckpt_colab', TIME_LIMIT='1e9')\n"
    "!cd /content/pkg && torchrun --nproc_per_node=1 kaggle_train.py",
]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": c} for c in cells]}
Path(__file__).with_name("persian-gpt-colab.ipynb").write_text(json.dumps(nb, indent=1), "utf-8")
print("ok")

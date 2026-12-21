import argaparse
import copy
import faulthandler
import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv
from multihead_qnn import MultiHeadQNNBlock

faulthandler.enable()
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
load_dotenv()
_raw_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_API_KEY") or "").strip()
HF_TOKEN = _raw_token if _raw_token else None

SEED = 42
MODEL_ID = "Qwen/Qwen3-0.6B"
TARGET_LAYER = 12
MAX_VAL_CHUNKS = 64
PROBE_CHUNKS = 16

S1_CKPT_DEFAULT = f"qnn_layer{TARGET_LAYER}_stage1.pt"
S2_CKPT_DEFAULT = f"qnn_layer{TARGET_LAYER}_stage2.pt"
OUT_FIG_DEFAULT = os.path.join("assets", "qnn_physics_diagnostics.png")
OUT_JSON_DEFAULT = os.path.join("assets", "qnn_physics_summary.json")

OBS_GROUPS = [
    ("Pauli X (8)", slice(0, 8), "#2563EB"),
    ("Pauli Y (8)", slice(8, 16), "#7C3AED"),
    ("Pauli Z (8)", slice(16, 24), "#059669"),
    ("Pauli ZZ (7)", slice(24, 31), "#D97706"),
    ("Identity I (1)", slice(31, 32), "#64748B"),
]
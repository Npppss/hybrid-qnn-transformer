import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from multihead_qnn import MultiHeadQNNBlock

model_id = "Qwen/Qwen3-0.6B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="cuda",
)

tokenizer = AutoTokenizer.from_pretrained(model_id)

# 1. Bekukan seluruh bobot base model
for param in model.parameters():
    param.requires_grad = False

# 2. Ganti 1 Transformer Block (Layer 12) dengan MultiHeadQNNBlock
qnn_block = MultiHeadQNNBlock(hidden_dim=model.config.hidden_size).to("cuda")
model.model.layers[12] = qnn_block

# Cek jumlah parameter yang dilatih
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Jumlah parameter yang dilatih: {trainable_params:,} ({trainable_params / 1e6:.2f} juta)")

# Tes forward pass & generate singkat
prompt = "Quantum computing is"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=20)

print("Output:", tokenizer.decode(outputs[0], skip_special_tokens=True))
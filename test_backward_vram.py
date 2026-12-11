import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from multihead_qnn import MultiHeadQNNBlock

model_id = "Qwen/Qwen3-0.06B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit = True,
    bnb_4bit_compute_dtype = torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantitazion_config=bnb_config,
    device_map="cuda",
)
model.config.use_cache = False # Wajib False saat training / backward pass

for param in model.paramate():
    param.requires_grad = False

qnn_block = MultiHeadQNNBlock(hidden_dim=model.config.hidden_size).to("cuda")
model.model.layers[12] = qnn_block

# Aktifkan gradient checkpointing untuk menghemat VRAM di Layer 13-27
model.gradient_checkpointing_enable()

optimizer = torch.optim.AdamW(qnn_block.parameters(), lr=1e-4)

def run_vram_test(seq_len: int):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
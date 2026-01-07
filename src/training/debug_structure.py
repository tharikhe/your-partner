from transformers import AutoModelForCausalLM
import torch

model_name = "microsoft/Phi-3-mini-4k-instruct"
print(f"Loading {model_name} to check module names...")
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, device_map="cpu")
print(model)
print("\n--- Linear Layers ---")
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        print(name)

from dataclasses import dataclass, field
from typing import Optional

@dataclass
class TrainingConfig:
    # Model Arguments
    base_model_name_or_path: str = "microsoft/Phi-3-mini-4k-instruct" # Smaller model better for CPU/Consumer HW
    adapter_path: str = "models/final"
    
    # Data Arguments
    train_file: str = "data/processed/train.jsonl"
    validation_file: str = "data/processed/validation.jsonl"
    
    # Training Arguments
    output_dir: str = "models/checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1 # Keep small for CPU/Low VRAM
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    logging_steps: int = 10
    save_steps: int = 100
    max_seq_length: int = 512
    gradient_checkpointing: bool = True # Crucial for low memory
    
    # LoRA Arguments
    use_lora: bool = True
    lora_r: int = 16 # Increased slightly for better learning
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Phi-3 specific modules
    target_modules: list = field(default_factory=lambda: ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"])
    
    # Hardware/Speed
    use_cpu: bool = True # Force CPU if no CUDA
    use_4bit: bool = False # 4-bit quantization usually requires GPU (bitsandbytes). CPU might need full precision or other types.

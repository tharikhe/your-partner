import sys
import os
from trainer import InstagramTrainer
from config import TrainingConfig

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def resume_training():
    print("=== IG Chat Replication: Resuming Training ===" )
    
    config = TrainingConfig()
    
    # Specify checkpoint to resume from
    resume_checkpoint = "models/checkpoints/checkpoint-400"
    
    trainer = InstagramTrainer(config)
    
    print("[1] Setting up tokenizer...")
    trainer.setup_tokenizer()
    
    print("[2] Processing dataset...")
    trainer.prepare_dataset()
    
    print("[3] Loading model (Max Power Mode)...")
    trainer.load_model()
    
    print(f"[4] Resuming training from {resume_checkpoint}...")
    print("Note: This utilizes full CPU capabilities.")
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    
    print("=== Training Complete ===")

if __name__ == "__main__":
    resume_training()

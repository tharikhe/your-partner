import sys
import os
from trainer import InstagramTrainer
from config import TrainingConfig

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def start_training():
    print("=== IG Chat Replication: Training Start ===")
    
    config = TrainingConfig()
    
    # Overrides if needed
    # config.num_train_epochs = 1 # Quick test
    
    trainer = InstagramTrainer(config)
    
    print("[1] Setting up tokenizer...")
    trainer.setup_tokenizer()
    
    print("[2] Processing dataset...")
    trainer.prepare_dataset()
    
    print("[3] Loading model (Max Power Mode)...")
    trainer.load_model()
    
    print("[4] Starting training loop...")
    print("Note: This utilizes full CPU capabilities.")
    trainer.train()
    
    print("=== Training Complete ===")

if __name__ == "__main__":
    start_training()

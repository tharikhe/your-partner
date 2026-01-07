import sys
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset

# Add src to path if running directly
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from training.config import TrainingConfig

class InstagramTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.tokenizer = None
        self.model = None

    def setup_tokenizer(self):
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model_name_or_path, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def prepare_dataset(self):
        print("Processing dataset (Pre-Model Load)...")
        dataset = load_dataset('json', data_files=self.config.train_file, split='train')

        def format_prompt(example):
            msgs = example['messages']
            try:
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False)
            except:
                text = f"<|user|>\n{msgs[0]['content']}<|end|>\n<|assistant|>\n{msgs[1]['content']}<|end|>"
            return {"text": text}

        # formatting
        dataset = dataset.map(format_prompt)
        # Tokenize
        self.tokenized_dataset = dataset.map(
            lambda samples: self.tokenizer(samples["text"], truncation=True, max_length=self.config.max_seq_length), 
            batched=True,
            desc="Tokenizing",
            load_from_cache_file=True # Important
        )
        print("Dataset processed and cached.")

    def load_model(self):
        print(f"Loading base model: {self.config.base_model_name_or_path}")
        device_map = "cpu" if self.config.use_cpu else "auto"
        print(f"Using device: {device_map}")
        
        # Load in float32 (Default) for Max CPU Speed (Max Power)
        # float16 is slower on older CPUs without AVX512-FP16
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model_name_or_path,
            device_map=device_map,
            trust_remote_code=True
        )

        # Apply LoRA
        if self.config.use_lora:
            print("Applying LoRA adapters...")
            
            # Critical fix for "element 0 of tensors does not require grad"
            # When using Gradient Checkpointing + LoRA, we must enable input grads
            if self.config.gradient_checkpointing:
                self.model.gradient_checkpointing_enable()
                self.model.enable_input_require_grads()
                self.model.config.use_cache = False # Incompatible with GC
            
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.target_modules
            )
            self.model = get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()

    def train(self, resume_from_checkpoint=None):
        if resume_from_checkpoint:
            print(f"Resuming training from checkpoint: {resume_from_checkpoint}")
        else:
            print("Starting training from scratch...")
            
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            use_cpu=self.config.use_cpu,
            gradient_checkpointing=self.config.gradient_checkpointing
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.tokenized_dataset,
            data_collator=DataCollatorForLanguageModeling(self.tokenizer, mlm=False)
        )

        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        
        print("Saving model...")
        trainer.model.save_pretrained(self.config.adapter_path)
        print(f"Model saved to {self.config.adapter_path}")

if __name__ == "__main__":
    config = TrainingConfig()
    trainer = InstagramTrainer(config)
    trainer.setup()
    # trainer.train() # Uncomment when data is ready

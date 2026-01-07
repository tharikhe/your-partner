import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import random
from transformers import TextIteratorStreamer
from threading import Thread

class InstagramGenerator:
    def __init__(self, base_model_path, adapter_path=None, device="cpu"):
        self.device = device
        print(f"Loading Base Model: {base_model_path}")
        
        # Load Base
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            device_map=self.device,
            torch_dtype=torch.float32 # Use float32 for CPU
        )

        # Load Adapter if provided
        if adapter_path:
            print(f"Loading LoRA Adapter: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        
        self.model.eval()

    def generate(self, prompt, max_new_tokens=100, temperature=0.7):
        # Format prompt with ChatML or simple struct
        # We trained on: <|user|>\n...\n<|assistant|>\n...
        
        # Construct prompt for inference
        full_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
        
        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        # Extract response part
        # Logic: find <|assistant|> and take everything after
        # Handle both piped and non-piped versions just in case
        if "<|assistant|>" in generated_text:
            response = generated_text.split("<|assistant|>")[-1]
        elif "<assistant>" in generated_text:
            response = generated_text.split("<assistant>")[-1]
        else:
            response = generated_text # Fallback

        # Retrieve the first turn only (Stop at end tokens or next user turn)
        stop_tokens = ["<|end|>", "<end>", "<|user|>", "<user>"]
        for stop in stop_tokens:
            if stop in response:
                response = response.split(stop)[0]
        
        return response.strip()

    def generate_stream(self, prompt, max_new_tokens=100, temperature=0.7):
        # Construct prompt
        full_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.device)
        
        # Setup streamer
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
            streamer=streamer
        )
        
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for new_text in streamer:
            yield new_text

if __name__ == "__main__":
    # Test
    base = "microsoft/Phi-3-mini-4k-instruct"
    adapter = "models/final" # won't exist yet
    # gen = InstagramGenerator(base, None) # Test base only
    # print(gen.generate("Hey, how are you?"))

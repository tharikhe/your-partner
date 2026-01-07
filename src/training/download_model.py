from transformers import AutoModelForCausalLM, AutoTokenizer
import sys

def download_model():
    model_name = "microsoft/Phi-3-mini-4k-instruct"
    print(f"Downloading {model_name}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True,
            device_map="cpu" # Download ensuring CPU compatibility logic isn't blocked
        )
        print("✅ Model downloaded successfully.")
        
        # Save to local cache directory if needed, but HF does this automatically in ~/.cache
        # We can also save to project dir if we want true offline portability
        # model.save_pretrained("models/base/phi-3")
        # tokenizer.save_pretrained("models/base/phi-3")
        
    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    download_model()

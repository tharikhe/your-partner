# Instagram Chat Behavior Replication System (Open Source Edition)

## Overview
This project aims to develop a completely free, local AI system that learns from your Instagram chat history to replicate a specific chatting behavior and personality.

## Logic Flow
1. **Data Processing**: Parse the Instagram JSON export to extract conversation pairs.
2. **Analysis**: Analyze the chat style (vocabulary, emojis, punctuation).
3. **Training**: Fine-tune a small Language Model (Llama 3.2 3B or Phi-3) using LoRA on your local machine.
4. **Inference**: Chat with the fine-tuned model offline.

## Setup Instructions

### Prerequisites
- Python 3.10+
- 16GB+ RAM recommended (32GB available)
- Instagram Data Export (JSON format)

### Installation
1. Create a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: For CPU-only PyTorch, you might want to run:*
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   ```

### Running
- Place your `instagram_export.json` in `data/raw/`.
- Run data processing: `python src/data_processing/parser.py` (Coming soon)

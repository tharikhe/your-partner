import streamlit as st
import time
import random
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv() # Load environment variables
import torch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.inference.generator import InstagramGenerator
from src.inference.gemini_generator import GeminiGenerator
from src.inference.remote_generator import RemoteGenerator

st.set_page_config(page_title="Meenakshi AI", page_icon="💬", layout="centered")

# --- CSS Styling ---
st.markdown("""
<style>
    .chat-message {
        padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex
    }
    .chat-message.user {
        background-color: #2b313e
    }
    .chat-message.bot {
        background-color: #475063
    }
    .chat-message .avatar {
      width: 20%;
    }
    .chat-message .message {
      width: 80%;
    }
</style>
""", unsafe_allow_html=True)

# --- State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "generator" not in st.session_state:
    st.session_state.generator = None

# --- Sidebar Controls ---
with st.sidebar:
    st.title("Settings")
    
    # Model Selection
    model_dir = "models/checkpoints"
    final_model_dir = "models/final"
    checkpoints = []
    
    # Check for checkpoints
    if os.path.exists(model_dir):
        checkpoints = [d for d in os.listdir(model_dir) if os.path.isdir(os.path.join(model_dir, d))]
        checkpoints = [f"checkpoints/{c}" for c in checkpoints if "checkpoint" in c]
    
    # Check for final model
    if os.path.exists(final_model_dir):
        checkpoints.append("final")

    # Add Gemini Option
    checkpoints.append("Gemini 1.5 Flash (Fast & Smart) ⚡")
    checkpoints.append("Cloud GPU (Fast & Accurate) ☁️")
    
    checkpoints.sort(reverse=True) # Newest first

    selected_checkpoint = st.selectbox("Select Model Version", ["None"] + checkpoints)
    
    # API Key for Gemini
    gemini_key = os.getenv("GEMINI_API_KEY") # Try to get from .env
    
    if "Gemini" in selected_checkpoint:
        # If not in env, ask user
        if not gemini_key:
            gemini_key = st.text_input("Enter Gemini API Key", type="password", help="Get it from aistudio.google.com")
            if not gemini_key:
                st.info("ℹ️ Get your free key at [Google AI Studio](https://aistudio.google.com/app/apikey)")
        else:
            st.success("✅ API Key Loaded from .env")

    # API URL for Cloud GPU
    cloud_api_url = None
    if "Cloud GPU" in selected_checkpoint:
        cloud_api_url = st.text_input("Enter ngrok Public URL", help="Paste the URL from your Colab notebook here")

    base_model = "microsoft/Phi-3-mini-4k-instruct"
    
    if st.button("Load Model"):
        if selected_checkpoint == "None":
            st.warning("Please select a checkpoint.")
        else:
            with st.spinner(f"Loading {selected_checkpoint}..."):
                try:
                    # Clean up old model
                    if st.session_state.generator:
                        del st.session_state.generator
                        torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    
                    if "Gemini" in selected_checkpoint:
                        if not gemini_key:
                            st.error("⚠️ API Key is required for Gemini!")
                            st.stop()
                        st.session_state.generator = GeminiGenerator(api_key=gemini_key)
                    
                    elif "Cloud GPU" in selected_checkpoint:
                        if not cloud_api_url:
                            st.error("⚠️ ngrok URL is required for Cloud GPU!")
                            st.stop()
                        st.session_state.generator = RemoteGenerator(cloud_api_url)

                    else:
                        adapter_path = os.path.join("models", selected_checkpoint)
                        st.session_state.generator = InstagramGenerator(
                            base_model_path=base_model,
                            adapter_path=adapter_path, 
                            device="cpu"
                        )
                    st.success("Model Loaded Successfully!")
                except Exception as e:
                    st.error(f"Error loading: {e}")

    st.divider()
    temperature = st.slider("Temperature (Creativity)", 0.1, 1.5, 0.7)
    max_tokens = st.slider("Max Response Length", 20, 200, 100)

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Area ---
st.title("Chat with Meenakshi 🤖")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Say something..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        if not st.session_state.generator:
            full_response = "⚠️ Model not loaded. Please select a checkpoint and click 'Load Model' in the sidebar."
            message_placeholder.error(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
        else:
            with st.spinner("Thinking..."): # Short spinner before stream starts
                try:
                    full_response = ""
                    message_placeholder.markdown("...")
                    
                    # Stream response
                    for chunk in st.session_state.generator.generate_stream(
                        prompt, 
                        max_new_tokens=max_tokens, 
                        temperature=temperature
                    ):
                        full_response += chunk
                        message_placeholder.markdown(full_response + "▌")
                    
                    message_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                except Exception as e:
                    st.error(f"Generation Error: {e}")

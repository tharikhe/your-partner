import streamlit as st
import pandas as pd
import json
import os
import glob
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Training Dashboard", page_icon="📈", layout="wide")

st.title("Model Training Dashboard 🧠")

# Paths - Dynamic based on script location
BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = os.path.join(BASE_DIR, "models", "checkpoints")
LOG_FILE = os.path.join(BASE_DIR, "models", "training_log.jsonl")

# --- Metrics ---
col1, col2, col3 = st.columns(3)

# Check for checkpoints
checkpoints = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "checkpoint-*")), key=os.path.getmtime)
latest_checkpoint = checkpoints[-1] if checkpoints else "None"

with col1:
    st.metric("Latest Checkpoint", Path(latest_checkpoint).name if latest_checkpoint != "None" else "None")

# --- Visualize Loss ---
# Option 1: Read from standard HF trainer_state.json in the latest checkpoint
loss_data = []

if latest_checkpoint != "None":
    state_file = os.path.join(latest_checkpoint, "trainer_state.json")
    if os.path.exists(state_file):
        with open(state_file, 'r') as f:
            state = json.load(f)
            history = state.get("log_history", [])
            for entry in history:
                if "loss" in entry:
                    loss_data.append({"step": entry["step"], "loss": entry["loss"], "type": "Training"})
                if "eval_loss" in entry:
                    loss_data.append({"step": entry["step"], "loss": entry["eval_loss"], "type": "Validation"})

if loss_data:
    df = pd.DataFrame(loss_data)
    fig = px.line(df, x="step", y="loss", color="type", title="Training Loss Curve")
    st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        min_loss = df[df["type"]=="Training"]["loss"].min()
        st.metric("Min Training Loss", f"{min_loss:.4f}")
    
    with col3:
         if not df[df["type"]=="Validation"].empty:
            min_val = df[df["type"]=="Validation"]["loss"].min()
            st.metric("Min Validation Loss", f"{min_val:.4f}")
else:
    st.info("No checkpoints found yet.")
    st.warning("Training on CPU is slow! The first checkpoint appears at Step 100.")
    st.markdown("""
    **Expected Wait Time:**
    - High-End CPU: ~30-45 mins
    - Standard CPU: ~60-90 mins
    
    *Please be patient. If your CPU is ~60-100%, it is working!* 🛠️
    """)
    
    if st.button("Refresh Now"):
        st.rerun()

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Resolve project root (chat_agent/)
ROOT_DIR = Path(__file__).resolve().parent.parent

# Model Paths for vLLM + LoRA serving
BASE_MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_ROOT = str(ROOT_DIR / "adapters")
PATIENT_DATA_ROOT = str(ROOT_DIR / "patient_data")

# vLLM Specific Configs
MAX_LORA_RANK = 32
MAX_LORAS = 4
GPU_UTILIZATION = 0.8
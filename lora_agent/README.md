# Clinical Decision Support Chat Agent - Patient-Specifc LoRA based

> **Note:** This project requires **Python 3.12**.

This directory contains a **ReAct-style conversational agent** built with **LangGraph** and **vLLM**. It serves as an interface for clinical decision support, allowing users to query patient data and run specific predictive models (e.g., length of stay, anemia risk) through natural language.

This directory also contains the implementation for Patient-specific LoRA data and training pipeline

## Key Components

*   **`src/agent.py`**: Defines the LangGraph workflow (`StateGraph`). It manages the conversation state, routes queries to the LLM (`router_node`), and handles tool execution (`tool_node`). It supports multi-turn conversations with memory (`MemorySaver`).
*   **`src/lora_backend.py`**: A custom inference engine wrapping **vLLM**. It dynamically loads **LoRA adapters** for specific patients to provide personalized clinical predictions.
*   **`chat_experiment.py`**: A script to simulate and test the agent's behavior across multiple patients and tasks.

* **`src/utils/process_data.py`**: Prepare training data for LoRA training

* **`src/adapters/lora_trainer.py`**: LoRA training Pipeline

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Prepare training data
```bash
bash scripts/process_data.sh
```

Train LoRA
```bash
bash scripts/train_lora.sh
```

Run the experiment script:
```bash
python chat_experiment.py
```

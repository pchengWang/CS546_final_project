import numpy as np
import os
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from config import BASE_MODEL_PATH, ADAPTER_ROOT, MAX_LORA_RANK, MAX_LORAS, GPU_UTILIZATION


VERBALIZERS = {
    "length_of_stay": {
        "short_stay": [f"[delta t={d}d] [EVENT=DISCHARGE]" for d in range(1, 8)],
        "long_stay":  ["[delta t=8d+] [EVENT=DISCHARGE]", "[EVENT=NO_DISCHARGE]"] 
    },
    "pancreatic_cancer": {
        "positive": ["[EVENT=CONDITION]"], 
        "negative": ["[EVENT=OTHER_EVENT]", "[EVENT=NO_DIAGNOSIS]"]
    },
    "anemia": {
        "normal":      ["[VAL=NORMAL]"],
        "mild":        ["[VAL=BIN_1]"],
        "moderate":    ["[VAL=BIN_2]"],
        "severe":      ["[VAL=BIN_3]"]
    }
}

class LoraEngine:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LoraEngine, cls).__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        print("--- [vLLM] Initializing Engine with Multi-LoRA Support ---")
        self.llm = LLM(
            model=BASE_MODEL_PATH,
            enable_lora=True,
            max_lora_rank=MAX_LORA_RANK,
            max_loras=MAX_LORAS,
            gpu_memory_utilization=GPU_UTILIZATION,
            enforce_eager=True,
        )
        
        self.tokenizer = self.llm.get_tokenizer()
        pass

    def predict(self, patient_id, task_name, history_context):
        # Actual swapping logic here...
        if VERBALIZERS[task_name] is None:
            raise ValueError(f"Task {task_name} not found in VERBALIZERS")
        
        task_mapping = VERBALIZERS.get(task_name)
        
        prompts_to_score = []
        metadata = [] 

        for label, patterns in task_mapping.items():
            for pattern in patterns:
                verbalizer_tokens = self.tokenizer.encode(pattern, add_special_tokens=False)
                num_tokens = len(verbalizer_tokens)

                # Concatenate History + Verbalizer
                full_text = f"{history_context} {pattern}"
            
                prompts_to_score.append(full_text)
                metadata.append({
                    "label": label, 
                    "token_len": num_tokens 
                })
        
        adapter_path = os.path.join(ADAPTER_ROOT, f"{patient_id}")
        lora_request = LoRARequest(
            lora_name=patient_id, 
            lora_int_id = int(patient_id),
            lora_path=adapter_path
        )
        
        sampling_params = SamplingParams(prompt_logprobs=1, max_tokens=1)
        
        outputs = self.llm.generate(prompts_to_score, sampling_params, lora_request=lora_request)
        
        
        label_scores = {k: [] for k in task_mapping.keys()}

        for i, output in enumerate(outputs):
            # output.prompt_logprobs is a list of dicts (one per token in the full prompt)
            seq_logprobs = output.prompt_logprobs
            
            # Retrieve the specific length of THIS verbalizer
            n_tokens = metadata[i]["token_len"]
            
            # Slice the last N tokens. This corresponds exactly to the verbalizer y
            relevant_logprobs_objects = seq_logprobs[-n_tokens:]
            

            current_seq_score = 0.0
            for logprob_dict in relevant_logprobs_objects:
                if logprob_dict:
                    current_seq_score += list(logprob_dict.values())[0].logprob

            # Store the sum of log-probs for this verbalizer sequence
            label = metadata[i]["label"]
            label_scores[label].append(current_seq_score)

        # Combine scores from multiple verbalizers for the same label 
        final_log_scores = {}
        for label, scores in label_scores.items():
            if scores:
                final_log_scores[label] = np.logaddexp.reduce(scores)
            else:
                final_log_scores[label] = -np.inf # Handle empty cases

        # Calculate P(label | history) 
        total_log_sum = np.logaddexp.reduce(list(final_log_scores.values()))
        
        probabilities = {
            k: np.exp(v - total_log_sum) 
            for k, v in final_log_scores.items()
        }

        # Select the label with the highest probability 
        predicted_label = max(probabilities, key=probabilities.get)
        confidence_score = probabilities[predicted_label]

        return {
            "prediction": predicted_label,
            "confidence": float(confidence_score),
            "all_probabilities": probabilities
        }
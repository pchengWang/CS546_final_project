"""
Patient-Specific LoRA Training using Tinker API
Next Event Prediction (NEP) Framework for Length of Stay Prediction

This script implements patient-specific fine-tuning of LLMs using the
Next Event Prediction objective on EHR data with compact serialization.
"""

import os
import json
import re
import glob
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import random
from datetime import datetime
import numpy as np
from collections import Counter
import argparse

import tinker
from tinker import types


@dataclass
class TrainingConfig:
    """Configuration for training"""
    # Model settings
    base_model: str = "meta-llama/Llama-3.1-8B-Instruct"  # Base LLM for fine-tuning
    lora_rank: int = 32  # LoRA rank

    # Training settings
    window_size: int = 16  # Number of events in context window
    num_training_epochs: int = 5  # Training epochs per patient
    learning_rate: float = 5e-5

    # Data settings
    patient_data_dir: str = "patient_json_data"
    max_sequence_length: int = 2048
    respect_cutoff_time: bool = True  # Filter events by cutoff time to avoid data leakage
    task:str = "los"

    # Checkpoint settings
    checkpoint_interval: int = 30  # Save checkpoint every N steps
    output_dir: str = "patient_lora_checkpoints"

    # Random seed
    random_seed: int = 42


class PatientDataProcessor:
    """Processes patient EHR data for Next Event Prediction with compact serialization"""

    def __init__(self, config: TrainingConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer

    def load_patient_data(self, patient_file: str) -> Dict[str, Any]:
        """Load patient data from JSON file"""
        with open(patient_file, 'r') as f:
            return json.load(f)

    def calculate_age_bracket(self, birthdate: str, reference_date: str = None) -> str:
        """Calculate age bracket from birthdate"""
        try:
            birth = datetime.strptime(birthdate.split()[0], "%Y-%m-%d")
            if reference_date:
                ref = datetime.strptime(reference_date.split('T')[0], "%Y-%m-%d")
            else:
                ref = datetime.now()

            age = ref.year - birth.year - ((ref.month, ref.day) < (birth.month, birth.day))

            # Return age bracket
            if age < 18:
                return "0-17"
            elif age < 25:
                return "18-24"
            elif age < 35:
                return "25-34"
            elif age < 45:
                return "35-44"
            elif age < 55:
                return "45-54"
            elif age < 65:
                return "55-64"
            elif age < 75:
                return "65-74"
            else:
                return "75+"
        except:
            return "UNKNOWN"

    def format_demographics(self, patient: Dict[str, Any], reference_date: str = None) -> str:
        """
        Format patient demographics as compact serialized header
        Example: [DEMOG] [AGE=50-54] [SEX=MALE] [RACE=WHITE] [ETHNICITY=NOT_HISPANIC]
        """
        age_bracket = self.calculate_age_bracket(patient['birthdate'], reference_date)

        # Normalize values to uppercase and replace spaces with underscores
        gender = patient.get('Gender', 'UNKNOWN').upper().replace(' ', '_')
        race = patient.get('Race', 'UNKNOWN').upper().replace(' ', '_')
        ethnicity = patient.get('Ethnicity', 'UNKNOWN').upper().replace(' ', '_')

        return (
            f"[DEMOG] "
            f"[AGE={age_bracket}] "
            f"[SEX={gender}] "
            f"[RACE={race}] "
            f"[ETHNICITY={ethnicity}]"
        )

    def format_event_compact(self, event: Dict[str, Any], is_first: bool = False) -> str:
        """
        Format a single event in compact serialized format
        Example: [delta_t=2m] [EVENT=lab] [CODE=LOINC:5794-3] [VAL=NEGATIVE]
        """
        parts = []

        # Time delta (START for first event)
        if is_first:
            parts.append("[delta_t=START]")
        else:
            time_delta = event.get('time_delta', '0min')
            parts.append(f"[delta_t={time_delta}]")

        # Event type
        event_type = event.get('EVENT', 'unknown')
        parts.append(f"[EVENT={event_type}]")

        # Code
        code = event.get('CODE', 'UNKNOWN')
        parts.append(f"[CODE={code}]")

        # Value (if present)
        if "VAL" in event:
            value = event['VAL']
            if re.search(r'\d', value) is None:
                value = value.upper().replace(' ', '_')
            unit = event.get('UNIT', '')
            if unit:
                parts.append(f"[val={value}{unit}]")
            else:
                parts.append(f"[val={value}]")

        return " ".join(parts)

    def get_cutoff_time(self, patient_data: Dict[str, Any]) -> Optional[datetime]:
        """Extract cutoff time from patient data"""
        if 'cutoff_time' in patient_data and len(patient_data['cutoff_time']) > 0:
            cutoff_str = patient_data['cutoff_time'][0]['cutoff']
            try:
                # Parse ISO format: "2009-09-03T23:59:00.000000000"
                return datetime.fromisoformat(cutoff_str.split('.')[0])
            except:
                return None
        return None

    def filter_events_by_cutoff(self,
                                events: List[Dict[str, Any]],
                                cutoff_time: datetime) -> List[Dict[str, Any]]:
        """Filter events to only include those before cutoff time (avoid data leakage)"""
        if not cutoff_time:
            return events

        filtered = []
        for event in events:
            try:
                event_time = datetime.strptime(event['time'], "%Y-%m-%d %H:%M:%S")
                if event_time < cutoff_time:
                    filtered.append(event)
                else:
                    break  # Events are chronological, so we can stop here
            except:
                # If parsing fails, include the event
                filtered.append(event)

        return filtered

    def create_instruction_prompt(self,
                                patient_info: Dict[str, Any],
                                history_events: List[Dict[str, Any]],
                                cutoff_time: Optional[datetime] = None) -> str:
        """
        Create instruction prompt for NEP with compact serialization
        """
        # Format demographics (use cutoff time as reference if available)
        reference_date = cutoff_time.isoformat() if cutoff_time else None
        demographics = self.format_demographics(patient_info['patient'], reference_date)

        # Format event history in compact format
        history_parts = []
        for i, event in enumerate(history_events):
            event_str = self.format_event_compact(event, is_first=(i == 0))
            history_parts.append(event_str)

        history_text = ", ".join(history_parts)

        # Create instruction with compact format
        instruction = f"""{demographics}

History: {history_text}

Next event:"""

        return instruction

    def format_target_event(self, event: Dict[str, Any], is_first: bool = False) -> str:
        """
        Format target event as compact serialized response
        IMPORTANT: Includes delta_t for inference - needed for LOS prediction
        """
        parts = []

        # Time delta - IMPORTANT for LOS prediction inference
        if is_first:
            parts.append("[delta_t=START]")
        else:
            time_delta = event.get('time_delta', '0min')
            parts.append(f"[delta_t={time_delta}]")

        # Event type
        event_type = event.get('type', 'unknown')
        parts.append(f"[type={event_type}]")

        # Code
        code = event.get('code', 'UNKNOWN')
        parts.append(f"[code={code}]")

        # Value (if present)
        if "VAL" in event:
            value = event['VAL']
            if re.search(r'\d', value) is None:
                value = value.upper().replace(' ', '_')
            unit = event.get('UNIT', '')
            if unit:
                parts.append(f"[val={value}{unit}]")
            else:
                parts.append(f"[val={value}]")

        return " ".join(parts)

    def create_sliding_windows(self,
                                patient_data: Dict[str, Any]) -> List[Tuple[str, str]]:
        """
        Create sliding windows of events for Next Event Prediction
        Respects cutoff time to avoid data leakage for downstream LOS prediction

        Returns list of (instruction, target) pairs
        """
        history = patient_data['history']
        patient_info = {'patient': patient_data['patient']}

        # Get cutoff time and filter events if configured
        cutoff_time = None
        if self.config.respect_cutoff_time:
            cutoff_time = self.get_cutoff_time(patient_data)
            if cutoff_time:
                history = self.filter_events_by_cutoff(history, cutoff_time)
                print(f"  Filtered to {len(history)} events before cutoff: {cutoff_time}")

        windows = []
        window_size = self.config.window_size

        # Create sliding windows: use events [i:i+window_size] to predict event [i+window_size]
        for i in range(len(history) - window_size):
            context_events = history[i:i+window_size]
            target_event = history[i+window_size]

            instruction = self.create_instruction_prompt(
                patient_info,
                context_events,
                cutoff_time
            )
            # Target event is never first (it follows the context window)
            target = self.format_target_event(target_event, is_first=False)

            windows.append((instruction, target))

        return windows

    def prepare_training_data(self,
                            instruction: str,
                            target: str) -> types.Datum:
        """
        Prepare a single training example in Tinker format

        For Next Event Prediction, we:
        1. Tokenize instruction + target
        2. Create input tokens (all tokens except last)
        3. Create target tokens (shifted by one)
        4. Mask instruction tokens (only train on target)
        """
        # Combine instruction and target
        full_text = instruction + " " + target

        # Tokenize
        tokens = self.tokenizer.encode(full_text, add_special_tokens=True)

        # Truncate if too long
        if len(tokens) > self.config.max_sequence_length:
            tokens = tokens[:self.config.max_sequence_length]

        # Create input and target sequences (shifted by one)
        input_tokens = tokens[:-1]
        target_tokens = tokens[1:]

        # Create loss weights - only compute loss on target part
        instruction_tokens = self.tokenizer.encode(instruction, add_special_tokens=True)
        instruction_length = len(instruction_tokens) - 1  # -1 for the shift

        weights = [0.0] * instruction_length + [1.0] * (len(target_tokens) - instruction_length)
        weights = weights[:len(target_tokens)]  # Ensure same length

        # Ensure at least some tokens have weight
        if sum(weights) == 0 and len(weights) > 0:
            weights[-1] = 1.0

        # Create Datum object
        datum = types.Datum(
            model_input=types.ModelInput.from_ints(tokens=input_tokens),
            loss_fn_inputs={
                "weights": weights,
                "target_tokens": target_tokens
            }
        )

        return datum


class PatientLoRATrainer:
    """Trains patient-specific LoRA adapters using Tinker"""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.tokenizer = None  # Will be set from training client
        self.data_processor = None  # Will be initialized after getting tokenizer

        # Initialize Tinker service client
        self.service_client = tinker.ServiceClient()

        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)

    def train_patient_lora(self, patient_file: str) -> str:
        """
        Train a patient-specific LoRA adapter

        Returns: path to saved model
        """
        patient_id = os.path.basename(patient_file).replace('.json', '')
        print(f"\n{'='*80}")
        print(f"Training LoRA for {patient_id}")
        print(f"{'='*80}")

        # Create training client first to get tokenizer
        print(f"Initializing LoRA training client (rank={self.config.lora_rank})...")
        training_client = self.service_client.create_lora_training_client(
            base_model=self.config.base_model,
        )

        # Get tokenizer from training client
        self.tokenizer = training_client.get_tokenizer()
        print(f"  Tokenizer obtained from training client")

        # Initialize data processor with tokenizer
        self.data_processor = PatientDataProcessor(self.config, self.tokenizer)

        # Load patient data
        print(f"\nLoading patient data from {patient_file}...")
        patient_data = self.data_processor.load_patient_data(patient_file)
        print(f"  Total events in file: {len(patient_data['history'])}")

        # Create training windows
        print(f"Creating sliding windows (window_size={self.config.window_size})...")
        windows = self.data_processor.create_sliding_windows(patient_data)
        print(f"  Created {len(windows)} training examples")

        if len(windows) == 0:
            print(f"WARNING: No training examples for {patient_id}, skipping...")
            return None

        # Show example of serialized format
        if len(windows) > 0:
            print(f"\nExample training instance (compact serialization):")
            print(f"Input: {windows[0][0][:200]}...")
            print(f"Target: {windows[0][1]}")

        # Prepare training data
        print("Preparing training data in Tinker format...")
        training_examples = []
        for instruction, target in windows:
            try:
                datum = self.data_processor.prepare_training_data(instruction, target)
                training_examples.append(datum)
            except Exception as e:
                print(f"  Warning: Failed to prepare datum: {e}")
                continue

        print(f"  Successfully prepared {len(training_examples)} training examples")

        if len(training_examples) == 0:
            print(f"ERROR: No valid training examples for {patient_id}, skipping...")
            return None

        # Training loop - sequential through windows following timeline order
        print(f"\nStarting training for {self.config.num_training_epochs} steps...")
        print(f"  Training sequentially through windows (no random sampling)")
        print(f"  Learning rate: {self.config.learning_rate}")

        for epoch in range(self.config.num_training_epochs):
            step = 0

            # Iterate through windows sequentially in timeline order
            for window_idx, example in enumerate(training_examples):

                # Train on single window
                batch = [example]

                # Forward-backward pass
                fwdbwd_future = training_client.forward_backward(
                    batch,
                    "cross_entropy"
                )

                # Optimizer step
                optim_future = training_client.optim_step(
                    types.AdamParams(learning_rate=self.config.learning_rate)
                )

                # Wait for results
                fwdbwd_result = fwdbwd_future.result()
                optim_result = optim_future.result()

                # Compute loss from logprobs (following Tinker demo pattern)
                logprobs = np.concatenate([output['logprobs'].tolist() for output in fwdbwd_result.loss_fn_outputs])
                weights = np.concatenate([ex.loss_fn_inputs['weights'].tolist() for ex in batch])
                loss = -np.dot(logprobs, weights) / weights.sum()

                # Log progress
                if window_idx % 5 == 0:
                    print(f"  Epoch: {epoch} - Window {window_idx}/{len(training_examples)} - Loss: {loss:.4f}")

                # Save checkpoint
                if step > 0 and step % self.config.checkpoint_interval == 0:
                    checkpoint_name = f"{patient_id}_step_{step}"
                    print(f"  Saving checkpoint: {checkpoint_name}")
                    training_client.save_state(checkpoint_name).result()

                step += 1

        # Final save and create sampling client
        print(f"\nTraining complete! Saving final model...")
        model_name = f"{patient_id}_final"
        sampling_client = training_client.save_weights_and_get_sampling_client(
            name=model_name
        )

        print(f"Model saved: {model_name}")
        print(f"Model path: {sampling_client.model_path}")

        return sampling_client.model_path

    def train_all_patients(self, patient_files: List[str] = None):
        """Train LoRA adapters for all patients"""
        if patient_files is None:
            # Get all patient files
            pattern = os.path.join(self.config.patient_data_dir, self.config.task, "patient_*.json")
            patient_files = sorted(glob.glob(pattern))

        print(f"\n{'='*80}")
        print(f"Patient-Specific LoRA Training Pipeline")
        print(f"{'='*80}")
        print(f"Found {len(patient_files)} patient files")
        print(f"\nTraining configuration:")
        print(f"  Base model: {self.config.base_model}")
        print(f"  LoRA rank: {self.config.lora_rank}")
        print(f"  Window size: {self.config.window_size}")
        print(f"  Training epochs: {self.config.num_training_epochs}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Respect cutoff time: {self.config.respect_cutoff_time}")
        print(f"  Output directory: {self.config.output_dir}")

        results = {}
        for i, patient_file in enumerate(patient_files, 1):
            print(f"\n{'='*80}")
            print(f"[{i}/{len(patient_files)}] Processing {patient_file}")
            print(f"{'='*80}")

            try:
                model_path = self.train_patient_lora(patient_file)
                patient_id = os.path.basename(patient_file).replace('.json', '')
                results[patient_id] = {
                    'status': 'success',
                    'model_path': model_path
                }
            except Exception as e:
                import traceback
                print(f"ERROR training {patient_file}:")
                print(traceback.format_exc())
                patient_id = os.path.basename(patient_file).replace('.json', '')
                results[patient_id] = {
                    'status': 'failed',
                    'error': str(e)
                }

        # Save training summary
        summary_file = os.path.join(self.config.output_dir, "training_summary.json")
        with open(summary_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n{'='*80}")
        print("Training Complete!")
        print(f"{'='*80}")
        print(f"Summary saved to: {summary_file}")
        print(f"Successful: {sum(1 for r in results.values() if r['status'] == 'success')}/{len(results)}")
        print(f"Failed: {sum(1 for r in results.values() if r['status'] == 'failed')}/{len(results)}")

        return results


def main(args):
    """Main training script"""
    # Set random seeds
    random.seed(42)
    np.random.seed(42)

    # Configuration
    config = TrainingConfig(
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        lora_rank=args.rank,
        window_size=args.window,
        num_training_epochs=args.epochs,
        learning_rate=args.lr,
        patient_data_dir="patient_json_data",
        task=args.task,
        output_dir="patient_lora_checkpoints",
        checkpoint_interval=30,
        respect_cutoff_time=True  # Important: avoid data leakage for prediction
    )

    # Initialize trainer
    trainer = PatientLoRATrainer(config)

    results = trainer.train_all_patients()

    return results

def get_parser():
    parser = argparse.ArgumentParser(description="Process Patient Data")
    parser.add_argument('--task', required=True, choices=['los', 'pan_diag', 'anemia'])
    parser.add_argument('--rank', required=True, default=32)
    parser.add_argument('--epochs', required=True, default=10)
    parser.add_argument('--lr', required=True, default=5e-5)
    parser.add_argument('--window', required=True, default=16)
    
    return parser

if __name__ == "__main__":
    # Check for API key
    if "TINKER_API_KEY" not in os.environ:
        print("="*80)
        print("ERROR: TINKER_API_KEY environment variable not set!")
        print("="*80)
        print("Please set it with: export TINKER_API_KEY='your-api-key-here'")
        print("Get your API key from: https://console.thinkingmachines.ai")
        exit(1)

    parser = get_parser()
    args = parser.parse_args()
    
    main(args)

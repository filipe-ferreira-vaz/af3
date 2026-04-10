import torch
import json
import os
import re
from tqdm import tqdm
from datasets import load_dataset
from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

# --- CONFIGURATION ---
QUOTA_LIMIT_GB = 950.0 
CACHE_DIR = os.getenv("HF_HOME", "/cfs/home/u036625/audio_project/cache")
OUTPUT_FILE = "mmau_mini_results.jsonl"
MODEL_ID = "nvidia/audio-flamingo-3-hf"
DATASET_ID = "gamma-lab-umd/MMAU-test-mini"

def extract_choice(text):
    """Isolates the multiple-choice letter from model output."""
    if not text:
        return None
    patterns = [
        r"(?:[Aa]nswer is|[Aa]nswer:|[Cc]hoice:)\s*[:\s]*([A-E])",
        r"\(([A-E])\)",
        r"^\s*([A-E])(?:\.|\s|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).upper()
    return None

def get_dir_size_gb(start_path):
    """Monitors disk usage to protect 1TB quota."""
    total_size = 0
    if not os.path.exists(start_path):
        return 0
    for dirpath, _, filenames in os.walk(start_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size / (1024**3)

def run_mmau_eval():
    # 1. Hardware & Model Initialization
    print(f"Loading weights for {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        MODEL_ID, 
        device_map="auto", 
        torch_dtype=torch.float16, 
        cache_dir=CACHE_DIR
    )

    # 2. Dataset Stream
    print(f"Connecting to {DATASET_ID}...")
    dataset = load_dataset(DATASET_ID, split="test", streaming=True, cache_dir=CACHE_DIR)
    
    correct_count = 0
    total_count = 0

    print(f"Starting MMAU Evaluation. Results: {OUTPUT_FILE}")

    with open(OUTPUT_FILE, "a") as f:
        for i, example in enumerate(tqdm(dataset, desc="Evaluating")):
            
            # Quota Guard
            if get_dir_size_gb(CACHE_DIR) > QUOTA_LIMIT_GB:
                print(f"\n[CRITICAL] Quota limit reached at index {i}.")
                break

            try:
                # 3. Schema-Specific Extraction (MMAU-test-mini)
                audio_obj = example.get("context")
                if audio_obj is None:
                    continue

                audio_data = audio_obj["array"]
                sr = audio_obj["sampling_rate"]
                
                instruction = example.get("instruction", "")
                choices_list = example.get("choices", [])
                choices_str = " ".join(choices_list)
                
                # Construct the final prompt
                question_text = f"{instruction}\nChoices: {choices_str}"
                
                # Normalize Ground Truth (extract 'A' from '(A) Man')
                raw_ground_truth = str(example.get("answer", "")).upper()
                gt_match = re.search(r"\(([A-E])\)", raw_ground_truth)
                ground_truth = gt_match.group(1) if gt_match else raw_ground_truth.strip()

                # 4. Prepare Inputs
                conversation = [{
                    "role": "user", "content": [
                        {"type": "text", "text": f"{question_text}\nOutput the letter of the correct choice directly."},
                        {"type": "audio", "content": audio_data, "sampling_rate": sr},
                    ],
                }]

                inputs = processor.apply_chat_template(
                    conversation, tokenize=True, add_generation_prompt=True, return_dict=True
                ).to(model.device)

                # Fix: Cast float32 features to float16 (model precision)
                if "input_features" in inputs:
                    inputs["input_features"] = inputs["input_features"].to(model.dtype)

                # 5. Inference
                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        outputs = model.generate(**inputs, max_new_tokens=50)
                
                raw_prediction = processor.batch_decode(
                    outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
                )[0]

                # 6. Scoring
                extracted_answer = extract_choice(raw_prediction)
                is_correct = (extracted_answer == ground_truth)
                
                total_count += 1
                if is_correct:
                    correct_count += 1

                # 7. Incremental Persistence
                result = {
                    "index": i,
                    "question": instruction,
                    "ground_truth": ground_truth,
                    "raw_output": raw_prediction,
                    "extracted": extracted_answer,
                    "is_correct": is_correct
                }
                f.write(json.dumps(result) + "\n")
                f.flush() # Force write to disk

                # --- DEBUG: Remove the following two lines for full run ---
                # print(f"\n[TEST] Prediction: {extracted_answer} | GT: {ground_truth}")
                # break 

            except Exception as e:
                print(f"\n[ERROR] Index {i}: {str(e)}")
                continue

    # Final Report
    if total_count > 0:
        acc = (correct_count / total_count) * 100
        print(f"\n--- Evaluation Complete ---")
        print(f"Total: {total_count} | Correct: {correct_count} | Accuracy: {acc:.2f}%")

if __name__ == "__main__":
    run_mmau_eval()
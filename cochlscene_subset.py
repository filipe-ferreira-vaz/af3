import torch
import json
import os
import random
import re
import librosa
from pathlib import Path
from tqdm import tqdm
from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

# --- CONFIGURATION ---
DATA_ROOT = "/cfs/collections/cylons/CochlScene/CochlScene/Test"
CACHE_DIR = os.getenv("HF_HOME", "/cfs/home/u036625/audio_project/cache")
OUTPUT_FILE = "cochl_stability_results.jsonl"
MODEL_ID = "nvidia/audio-flamingo-3-hf"
SAMPLES_PER_CLASS = 10  # Start small to verify the fix

def run_stable_eval():
    # 1. Precise Model Loading
    print(f"Loading {MODEL_ID} in float16...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        MODEL_ID, 
        device_map="auto", 
        torch_dtype=torch.float16, # Strict precision enforcement
        cache_dir=CACHE_DIR
    )
    model.eval()

    # 2. Stratified Sampling logic
    all_classes = [d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))]
    eval_list = []
    random.seed(42) # For reproducibility

    for cls in all_classes:
        cls_path = Path(DATA_ROOT) / cls
        files = list(cls_path.glob("*.wav"))
        random.shuffle(files)
        eval_list.extend(files[:SAMPLES_PER_CLASS])
    
    random.shuffle(eval_list)
    print(f"Queue: {len(eval_list)} files across {len(all_classes)} classes.")

    # 3. Inference Loop
    correct_count = 0
    total_count = 0

    with open(OUTPUT_FILE, "a") as f:
        for path in tqdm(eval_list, desc="Evaluating"):
            try:
                # Audio Processing: Explicit 16kHz
                audio_data, sr = librosa.load(path, sr=16000)
                
                # Normalization check to prevent signal clipping/overflow
                if audio_data.max() > 0:
                    audio_data = audio_data / (audio_data.max() + 1e-6)

                ground_truth = path.parent.name.lower()
                
                conversation = [{
                    "role": "user", "content": [
                        {"type": "text", "text": "Identify the acoustic scene. Output only the category name."},
                        {"type": "audio", "content": audio_data, "sampling_rate": sr},
                    ],
                }]

                # Apply Template
                inputs = processor.apply_chat_template(
                    conversation, tokenize=True, add_generation_prompt=True, return_dict=True
                ).to(model.device)

                # CRITICAL FIX: Cast all tensors to model precision
                if "input_features" in inputs:
                    inputs["input_features"] = inputs["input_features"].to(model.dtype)
                if "input_ids" in inputs:
                    inputs["input_ids"] = inputs["input_ids"].to(torch.long)

                # 4. Constrained Generation
                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        outputs = model.generate(
                            **inputs, 
                            max_new_tokens=15, 
                            do_sample=False,        # Greedy decoding to stop loops
                            repetition_penalty=1.2  # Penalize '!!!!' sequences
                        )
                
                prediction = processor.batch_decode(
                    outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
                )[0].strip().lower()

                # Clean up prediction (remove trailing punctuation)
                prediction = re.sub(r'[^\w\s]', '', prediction)

                # 5. Scoring and Persistence
                is_correct = (ground_truth in prediction)
                total_count += 1
                if is_correct: correct_count += 1

                f.write(json.dumps({
                    "file": path.name,
                    "gt": ground_truth,
                    "pred": prediction,
                    "correct": is_correct
                }) + "\n")
                f.flush()

            except Exception as e:
                print(f"\n[ERROR] {path.name}: {e}")
                continue

    if total_count > 0:
        print(f"\nFinal Accuracy: {(correct_count / total_count) * 100:.2f}%")

if __name__ == "__main__":
    run_stable_eval()
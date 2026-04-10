import torch
import json
import os
import re
from pathlib import Path
from tqdm import tqdm
from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
import librosa

# --- CONFIGURATION ---
DATA_ROOT = "/cfs/collections/cylons/CochlScene/CochlScene/Test"
CACHE_DIR = os.getenv("HF_HOME", "/cfs/home/u036625/audio_project/cache")
OUTPUT_FILE = "cochlscene_results.jsonl"
MODEL_ID = "nvidia/audio-flamingo-3-hf"

def run_cochl_eval():
    # 1. Hardware & Model Initialization
    print(f"Loading weights for {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        MODEL_ID, 
        device_map="auto", 
        torch_dtype=torch.float16, 
        cache_dir=CACHE_DIR
    )

    # 2. Build File List (Recursive search for .wav)
    audio_paths = list(Path(DATA_ROOT).rglob("*.wav"))
    print(f"Found {len(audio_paths)} audio files in {DATA_ROOT}")
    
    correct_count = 0
    total_count = 0

    with open(OUTPUT_FILE, "a") as f:
        for i, path in enumerate(tqdm(audio_paths, desc="Evaluating CochlScene")):
            try:
                # 3. Label Extraction (Folder name is the class)
                ground_truth = path.parent.name.lower() 
                
                # Load and resample to 16kHz for AF3 stability
                audio_data, sr = librosa.load(path, sr=16000)
                
                # 4. Prepare Inputs
                conversation = [{
                    "role": "user", "content": [
                        {"type": "text", "text": "Identify the acoustic scene in this audio. Output only the category name."},
                        {"type": "audio", "content": audio_data, "sampling_rate": sr},
                    ],
                }]

                inputs = processor.apply_chat_template(
                    conversation, tokenize=True, add_generation_prompt=True, return_dict=True
                ).to(model.device)

                # Precision cast for float16
                if "input_features" in inputs:
                    inputs["input_features"] = inputs["input_features"].to(model.dtype)

                # 5. Inference
                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        outputs = model.generate(**inputs, max_new_tokens=20)
                
                prediction = processor.batch_decode(
                    outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
                )[0].strip().lower()

                # 6. Scoring (Keyword match)
                is_correct = (ground_truth in prediction)
                
                total_count += 1
                if is_correct:
                    correct_count += 1

                # 7. Incremental Persistence
                result = {
                    "index": i,
                    "file": str(path),
                    "ground_truth": ground_truth,
                    "prediction": prediction,
                    "is_correct": is_correct
                }
                f.write(json.dumps(result) + "\n")
                f.flush()

            except Exception as e:
                print(f"\n[ERROR] File {path}: {str(e)}")
                continue

    # Final Report
    if total_count > 0:
        print(f"\nAccuracy: {(correct_count / total_count) * 100:.2f}%")

if __name__ == "__main__":
    run_cochl_eval() # Run evaluation
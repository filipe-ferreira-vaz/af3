import torch
from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
import librosa
import os

# --- CONFIGURATION ---
MODEL_ID = "nvidia/audio-flamingo-3-hf"
CACHE_DIR = os.getenv("HF_HOME", "/cfs/home/u036625/audio_project/cache")

def run_chat():
    # 1. Load Model Once
    print(f"Loading {MODEL_ID} into VRAM...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", torch_dtype=torch.float16, cache_dir=CACHE_DIR
    )

    # 2. Initial Audio Load
    audio_path = input("\nEnter path to audio file: ").strip()
    if not os.path.exists(audio_path):
        print("File not found. Exiting.")
        return
    
    audio, sr = librosa.load(audio_path, sr=16000)
    print(f"Audio loaded: {audio_path} ({len(audio)/sr:.2f}s)")

    print("\n--- AF3 Chat Active ---")
    print("Type 'exit' to quit, 'change' to load a new audio file.")
    print("Type 'think' at the start of your question for Reasoning Mode.")

    while True:
        user_input = input("\nUser: ").strip()
        
        if user_input.lower() == 'exit':
            break
        if user_input.lower() == 'change':
            audio_path = input("New audio path: ").strip()
            audio, sr = librosa.load(audio_path, sr=16000)
            continue

        # 3. Handle On-Demand Thinking
        use_thinking = user_input.lower().startswith("think")
        if use_thinking:
            query = user_input[5:].strip()
            # Injecting a Chain-of-Thought trigger into the prompt
            prompt = f"Analysis: Think step-by-step about the acoustic properties. Question: {query}"
        else:
            prompt = user_input

        # 4. Multimodal Construction
        conversation = [{
            "role": "user",
            "content": [
                {"type": "audio", "content": audio, "sampling_rate": sr},
                {"type": "text", "text": prompt},
            ],
        }]

        inputs = processor.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True, return_dict=True
        ).to(model.device)

        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(model.dtype)

        # 5. Inference
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model.generate(**inputs, max_new_tokens=300 if use_thinking else 128)

        response = processor.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]
        
        print(f"\nAF3: {response}")

if __name__ == "__main__":
    run_chat()
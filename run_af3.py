import torch
import sys
from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

def run_inference(audio_path, prompt_text):
    # The model ID on Hugging Face
    model_id = "nvidia/audio-flamingo-3-hf"
    
    # Load the processor
    processor = AutoProcessor.from_pretrained(model_id)
    
    # Load the model
    # device_map="auto" will automatically respect the CUDA_VISIBLE_DEVICES 
    # environment variable set in your shell.
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        model_id, 
        device_map="auto",
        torch_dtype=torch.float16
    )

    # Define the conversation structure
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "audio", "path": audio_path},
            ],
        }
    ]

    # Prepare inputs
    inputs = processor.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    ).to(model.device)

    # Generate output
    print(f"Running inference on {model.device}...")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model.generate(**inputs, max_new_tokens=500)
    
    # Decode response
    decoded_outputs = processor.batch_decode(
        outputs[:, inputs.input_ids.shape[1]:], 
        skip_special_tokens=True
    )
    
    return decoded_outputs[0]

if __name__ == "__main__":
    # Ensure you provide the path to your audio file in /cfs/home/u036625/
    SAMPLE_AUDIO = "amen_break.wav" 
    PROMPT = "Describe the audio content."
    
    result = run_inference(SAMPLE_AUDIO, PROMPT)
    print(f"\nResult: {result}")
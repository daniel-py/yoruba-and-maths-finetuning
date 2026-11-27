# Cell 1: mount Google Drive

from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/ncert_math_qwen_finetune"
os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
print(f"Checkpoints will be saved to: {DRIVE_OUTPUT_DIR}")


# Cell 2: install dependencies

!pip install -q unsloth transformers datasets accelerate peft trl bitsandbytes


# Cell 3: load the maths model and set up LoRA

import torch
from unsloth import FastLanguageModel

# Using Qwen2.5-Math - specialized for mathematical reasoning
MODEL_NAME = "unsloth/Qwen2.5-Math-1.5B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,  # Longer for math solutions
    load_in_4bit=True,
    dtype=None,
)

# LoRA config - higher rank for math reasoning
model = FastLanguageModel.get_peft_model(
    model,
    r=32,  # Higher rank for better math learning
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    use_gradient_checkpointing="unsloth",
)

print(f"Loaded {MODEL_NAME}")


# Cell 4: load and format the dataset

from datasets import load_dataset
import json

# Option A: Load from local JSONL (created by ncert_math_dataset.py)
DATASET_PATH = "/content/drive/MyDrive/ncert_math_dataset/ncert_math_combined.jsonl"

# Option B: Load from HuggingFace Hub (if you uploaded it)
# dataset = load_dataset("YOUR_USERNAME/ncert-math-combined", split="train")

# Load local JSONL
data = []
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))

from datasets import Dataset
dataset = Dataset.from_list(data)
print(f"Loaded {len(dataset)} samples")


# Format for Qwen2.5-Math instruct format
def format_math_example(example):
    """Format with math chain-of-thought structure."""
    
    # Build the prompt
    if example["input"]:
        prompt = (
            f"### Problem:\n{example['input']}\n\n"
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Solution:\n{example['output']}"
            f"{tokenizer.eos_token}"
        )
    else:
        prompt = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
            f"{tokenizer.eos_token}"
        )
    
    return {"text": prompt}

dataset = dataset.map(format_math_example, remove_columns=dataset.column_names)

# Preview a sample
print("\n--- Sample formatted prompt ---")
print(dataset[0]["text"][:500])


# Cell 5: train the model

from transformers import TrainingArguments
from trl import SFTTrainer

training_args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,  # Effective batch size = 16
    warmup_steps=100,
    max_steps=5000,  # Increased to reach NCERT data (Curriculum Learning)
    learning_rate=1e-4,  # Lower LR to prevent overfitting
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=20,
    save_steps=250,
    output_dir=DRIVE_OUTPUT_DIR,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    seed=42,
    save_total_limit=3,  # Keep only last 3 checkpoints
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    args=training_args,
)

print("Starting training (Resuming from last checkpoint)...")
trainer.train(resume_from_checkpoint=True)

# Save final model
model.save_pretrained(f"{DRIVE_OUTPUT_DIR}/final_model")
tokenizer.save_pretrained(f"{DRIVE_OUTPUT_DIR}/final_model")
print(f"Model saved to {DRIVE_OUTPUT_DIR}/final_model")


# Cell 6: test inference

FastLanguageModel.for_inference(model)

# Test with a math problem
test_prompts = [
    "### Problem:\nSolve for x: 2x + 5 = 15\n\n### Instruction:\nSolve step by step.\n\n### Solution:\n",
    "### Problem:\nFind the area of a circle with radius 7 cm.\n\n### Instruction:\nShow your work.\n\n### Solution:\n",
    "### Instruction:\nExplain the Pythagorean theorem.\n\n### Response:\n",
]

print("\n" + "="*60)
print("INFERENCE TEST")
print("="*60)

for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n{response}")
    print("-"*40)


# Cell 7 (optional): merge and export for deployment

# Uncomment to merge LoRA weights and save full model

# merged_model = model.merge_and_unload()
# merged_model.save_pretrained(f"{DRIVE_OUTPUT_DIR}/merged_model")
# tokenizer.save_pretrained(f"{DRIVE_OUTPUT_DIR}/merged_model")
# print("Merged model saved")

# Export to GGUF for llama.cpp (optional)
# model.save_pretrained_gguf(f"{DRIVE_OUTPUT_DIR}/gguf", tokenizer, quantization_method="q4_k_m")

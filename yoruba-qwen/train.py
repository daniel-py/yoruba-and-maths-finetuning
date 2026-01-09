# ============================================================
# CELL 1: MOUNT GOOGLE DRIVE
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

# Create output directory on Drive
import os
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/yoruba_qwen_finetune"
os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
print(f"Checkpoints will be saved to: {DRIVE_OUTPUT_DIR}")


# ============================================================
# CELL 2: INSTALL DEPENDENCIES
# ============================================================

!pip install -q unsloth transformers datasets accelerate peft trl bitsandbytes


# ============================================================
# CELL 3: LOAD MODEL & SETUP LORA
# ============================================================

import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer


MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = MODEL_NAME,
    max_seq_length = 1024,
    load_in_4bit = True,
    dtype = None,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    lora_alpha = 16,
    lora_dropout = 0.05,
    bias = "none",
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    use_gradient_checkpointing = "unsloth",
)



# ============================================================
# CELL 4: LOAD & FORMAT DATASET
# ============================================================

DATASET_ID = "Remithefirst/yoruba-academic-wikipedia-qa"
dataset = load_dataset(DATASET_ID, split="train")
print(dataset)


def format_example(example):
    prompt = (
        "### Instruction:\n"
        f"{example['instruction']}\n\n"
        "### Response:\n"
        f"{example['output']}"
        f"{tokenizer.eos_token}"
    )
    return {"text": prompt}

dataset = dataset.map(format_example, remove_columns=dataset.column_names)


# ============================================================
# CELL 5: TRAIN THE MODEL (with Drive backup)
# ============================================================

import os
from google.colab import drive

# Ensure Drive is mounted and output dir exists
if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')

DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/yoruba_qwen_finetune"
os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
print(f"✓ Checkpoints will save to: {DRIVE_OUTPUT_DIR}")

training_args = TrainingArguments(
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 8,
    warmup_steps = 50,
    max_steps = 1000,          # ~2–3 epochs for 5k samples
    learning_rate = 2e-4,
    fp16 = not torch.cuda.is_bf16_supported(),
    bf16 = torch.cuda.is_bf16_supported(),
    logging_steps = 10,
    save_steps = 100,          # Save more frequently!
    output_dir = DRIVE_OUTPUT_DIR,
    optim = "adamw_8bit",
    weight_decay = 0.01,
    lr_scheduler_type = "cosine",
    seed = 42,
)


trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 1024,
    args = training_args,
)


trainer.train()

# Immediately save after training completes
model.save_pretrained(f"{DRIVE_OUTPUT_DIR}/final_model")
tokenizer.save_pretrained(f"{DRIVE_OUTPUT_DIR}/final_model")
print(f"✓ Model saved to {DRIVE_OUTPUT_DIR}/final_model")


# ============================================================
# CELL 6: SAVE MODEL TO DRIVE & TEST INFERENCE
# ============================================================

# # Save the final model
# model.save_pretrained(f"{DRIVE_OUTPUT_DIR}/final_model")
# tokenizer.save_pretrained(f"{DRIVE_OUTPUT_DIR}/final_model")
# print(f"Model saved to {DRIVE_OUTPUT_DIR}/final_model")

FastLanguageModel.for_inference(model)

prompt = "### Instruction:\nKí ni photosynthesis?\n\n### Response:\n"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens = 200,
    do_sample = True,
    temperature = 0.7,
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))

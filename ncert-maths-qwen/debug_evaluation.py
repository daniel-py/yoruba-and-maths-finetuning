# ============================================================
# Debug Evaluation - See Full Model Outputs
# ============================================================

!pip install -q unsloth transformers datasets torch

from google.colab import drive
drive.mount('/content/drive')

import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
import re

# Load BASE model
MODEL_NAME = "unsloth/Qwen2.5-Math-1.5B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)

FastLanguageModel.for_inference(model)
print(f"✓ Loaded: {MODEL_NAME}\n")

# Load GSM8K
gsm8k_test = load_dataset("openai/gsm8k", "main", split="test")

# Test on 5 samples to see full outputs
print("="*80)
print("DEBUGGING: Full Model Outputs")
print("="*80)

for i in range(5):
    example = gsm8k_test[i]
    question = example["question"]
    correct_answer = example["answer"].split("####")[-1].strip()
    
    print(f"\n{'='*80}")
    print(f"SAMPLE {i+1}")
    print(f"{'='*80}")
    print(f"\n📝 Question:\n{question}\n")
    print(f"✅ Correct Answer: {correct_answer}\n")
    
    # Try different prompt formats
    
    print("-" * 40)
    print("FORMAT 1: Chat Template")
    print("-" * 40)
    messages = [
        {"role": "system", "content": "You are a helpful math assistant."},
        {"role": "user", "content": question}
    ]
    
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    response1 = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Full Output:\n{response1}\n")
    
    # Extract answer
    numbers = re.findall(r'[0-9]+\.?[0-9]*', response1)
    extracted = numbers[-1] if numbers else "NONE"
    print(f"🔍 Extracted Answer: {extracted}")
    print(f"✓/✗: {'CORRECT' if extracted == correct_answer else 'WRONG'}")
    
    print("\n" + "-" * 40)
    print("FORMAT 2: Simple Prompt")
    print("-" * 40)
    
    simple_prompt = f"Question: {question}\n\nAnswer:"
    inputs = tokenizer(simple_prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    response2 = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Full Output:\n{response2}\n")
    
    numbers = re.findall(r'[0-9]+\.?[0-9]*', response2)
    extracted = numbers[-1] if numbers else "NONE"
    print(f"🔍 Extracted Answer: {extracted}")
    print(f"✓/✗: {'CORRECT' if extracted == correct_answer else 'WRONG'}")
    
    print("\n" + "="*80)
    input("Press Enter to see next sample...")

print("\n\n📊 ANALYSIS:")
print("Look at the outputs above and check:")
print("1. Is the model generating coherent solutions?")
print("2. Is it reaching the correct final answer in the text?")
print("3. Is our answer extraction regex failing?")
print("4. Which prompt format works better?")

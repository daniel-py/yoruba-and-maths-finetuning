# ============================================================
# Baseline Model Evaluation (Before Fine-tuning)
# ============================================================
# Test the base Qwen2.5-Math-1.5B-Instruct model on GSM8K
# to establish baseline performance before fine-tuning

# ============================================================
# CELL 1: INSTALL DEPENDENCIES
# ============================================================

!pip install -q unsloth transformers datasets torch

# ============================================================
# CELL 2: LOAD BASE MODEL (NOT FINE-TUNED)
# ============================================================

import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
import re

# Load the BASE model (before any fine-tuning)
MODEL_NAME = "unsloth/Qwen2.5-Math-1.5B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)

FastLanguageModel.for_inference(model)
print(f"✓ Loaded BASE model (no fine-tuning): {MODEL_NAME}")


# ============================================================
# CELL 3: LOAD GSM8K TEST SET
# ============================================================

print("Loading GSM8K test set...")
gsm8k_test = load_dataset("openai/gsm8k", "main", split="test")
print(f"✓ Loaded {len(gsm8k_test)} test samples")


# ============================================================
# CELL 4: EVALUATION FUNCTIONS
# ============================================================

def extract_final_answer(text):
    """Extract the final numeric answer from model response."""
    # Look for common patterns
    patterns = [
        r'final answer is:?\s*([0-9.,]+)',
        r'answer:\s*([0-9.,]+)',
        r'=\s*([0-9.,]+)\s*$',
        r'therefore,?\s*([0-9.,]+)',
        r'\\boxed\{([0-9.,]+)\}',  # LaTeX boxed format
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return match.group(1).replace(',', '')
    
    # Return last number found
    numbers = re.findall(r'[0-9]+\.?[0-9]*', text)
    return numbers[-1] if numbers else ""


def generate_answer(model, tokenizer, question):
    """Generate answer for a math problem using Qwen2.5 chat format."""
    # Use Qwen2.5's native chat format
    messages = [
        {"role": "system", "content": "You are a helpful math assistant. Always provide step-by-step solutions."},
        {"role": "user", "content": question}
    ]
    
    # Apply chat template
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
        temperature=1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract assistant's response - the output includes markers like:
    # "system\n...\nuser\n...\nassistant\n[actual response]"
    if "\nassistant\n" in response:
        response = response.split("\nassistant\n")[-1].strip()
    elif "assistant" in response.lower():
        # Fallback: try to get everything after "assistant"
        parts = response.lower().split("assistant")
        if len(parts) > 1:
            # Find where "assistant" appears in original text
            idx = response.lower().rfind("assistant")
            response = response[idx + len("assistant"):].strip()
    
    return response


# ============================================================
# CELL 5: RUN BASELINE EVALUATION
# ============================================================

print("\n" + "="*60)
print("BASELINE EVALUATION (Before Fine-tuning)")
print("="*60 + "\n")

correct = 0
total = 0
max_samples = 100

# Sample for evaluation
eval_samples = gsm8k_test.shuffle(seed=42).select(range(min(max_samples, len(gsm8k_test))))

for i, example in enumerate(eval_samples):
    question = example["question"]
    # GSM8K answer format: "#### 42"
    correct_answer = example["answer"].split("####")[-1].strip()
    
    # Generate model answer
    try:
        model_response = generate_answer(model, tokenizer, question)
        model_answer = extract_final_answer(model_response)
        correct_answer_num = extract_final_answer(correct_answer)
        
        # Simple comparison
        is_correct = (model_answer == correct_answer_num)
        
        if is_correct:
            correct += 1
        total += 1
        
        if (i + 1) % 10 == 0:
            print(f"Evaluated {i+1}/{max_samples}: Accuracy = {correct/total*100:.1f}%")
    
    except Exception as e:
        print(f"Error on sample {i}: {e}")
        continue

baseline_accuracy = correct / total * 100 if total > 0 else 0
print(f"\n✅ BASELINE GSM8K Accuracy: {baseline_accuracy:.1f}% ({correct}/{total})")

# ============================================================
# CELL 6: COMPARISON
# ============================================================

print("\n" + "="*60)
print("COMPARISON")
print("="*60)
print(f"\nBASELINE (Base Model):     {baseline_accuracy:.1f}%")
print(f"FINE-TUNED Model:          44.0% (from your previous run)")
print(f"\nDifference:                {baseline_accuracy - 44.0:.1f}%")

if baseline_accuracy < 44:
    print("\n⚠️ ISSUE: Base model is also performing poorly!")
    print("This suggests an evaluation or prompt format problem.")
elif baseline_accuracy > 60:
    print("\n⚠️ WARNING: Fine-tuning caused significant degradation!")
    print("The model forgot its math reasoning during training.")
else:
    print("\n✓ Both models performing similarly - evaluation might be the issue.")

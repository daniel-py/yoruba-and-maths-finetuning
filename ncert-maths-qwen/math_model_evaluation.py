# ============================================================
# NCERT Math Model Evaluation Script
# ============================================================
# Evaluates fine-tuned model on:
# 1. Held-out NCERT problems (if available)
# 2. GSM8K test (zero-shot)
# 3. MATH test (zero-shot)

# ============================================================
# CELL 1: INSTALL DEPENDENCIES
# ============================================================

!pip install -q unsloth transformers datasets torch evaluate

# ============================================================
# CELL 2: MOUNT DRIVE & LOAD MODEL
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
import re
import json

# Load your fine-tuned model
MODEL_PATH = "/content/drive/MyDrive/ncert_math_qwen_finetune/final_model"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)

FastLanguageModel.for_inference(model)
print(f"✓ Loaded model from {MODEL_PATH}")


# ============================================================
# CELL 3: EVALUATION FUNCTIONS
# ============================================================

def extract_final_answer(text):
    """Extract the final numeric answer from model response."""
    # Look for common patterns
    patterns = [
        r'final answer is:?\s*([0-9.,]+)',
        r'answer:\s*([0-9.,]+)',
        r'=\s*([0-9.,]+)\s*$',
        r'therefore,?\s*([0-9.,]+)',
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


def evaluate_dataset(model, tokenizer, dataset_name, dataset, max_samples=100):
    """Evaluate model on a dataset."""
    print(f"\n{'='*60}")
    print(f"Evaluating on {dataset_name}")
    print(f"{'='*60}\n")
    
    correct = 0
    total = 0
    
    # Sample for faster evaluation
    eval_samples = dataset.shuffle(seed=42).select(range(min(max_samples, len(dataset))))
    
    for i, example in enumerate(eval_samples):
        # Get question and correct answer
        if dataset_name == "GSM8K":
            question = example["question"]
            # GSM8K answer format: "#### 42"
            correct_answer = example["answer"].split("####")[-1].strip()
        elif dataset_name == "MATH":
            question = example["problem"]
            correct_answer = example["solution"]
        else:
            continue
        
        # Generate model answer
        try:
            model_response = generate_answer(model, tokenizer, question)
            model_answer = extract_final_answer(model_response)
            correct_answer_num = extract_final_answer(correct_answer)
            
            # Simple comparison (can be improved)
            is_correct = (model_answer == correct_answer_num)
            
            if is_correct:
                correct += 1
            total += 1
            
            if (i + 1) % 10 == 0:
                print(f"Evaluated {i+1}/{len(eval_samples)}: Accuracy = {correct/total*100:.1f}%")
        
        except Exception as e:
            print(f"Error on sample {i}: {e}")
            continue
    
    accuracy = correct / total * 100 if total > 0 else 0
    print(f"\n✅ Final {dataset_name} Accuracy: {accuracy:.1f}% ({correct}/{total})")
    
    return accuracy


# ============================================================
# CELL 4: EVALUATE ON GSM8K (Zero-Shot)
# ============================================================

print("Loading GSM8K test set...")
gsm8k_test = load_dataset("openai/gsm8k", "main", split="test")

gsm8k_accuracy = evaluate_dataset(model, tokenizer, "GSM8K", gsm8k_test, max_samples=100)


# ============================================================
# CELL 5: EVALUATE ON MATH (Zero-Shot)
# ============================================================

print("\nLoading MATH test set...")
math_test = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="test")

math_accuracy = evaluate_dataset(model, tokenizer, "MATH", math_test, max_samples=50)


# ============================================================
# CELL 6: EVALUATE ON HELD-OUT NCERT (if available)
# ============================================================

# If you have a separate NCERT test set, load it here
# For now, manual testing:

print("\n" + "="*60)
print("Manual NCERT Testing")
print("="*60 + "\n")

ncert_test_problems = [
    "Find the value of x if 2x + 5 = 15",
    "Calculate the area of a circle with radius 7 cm.",
    "Solve the equation x² - 5x + 6 = 0",
]

for problem in ncert_test_problems:
    print(f"\nProblem: {problem}")
    response = generate_answer(model, tokenizer, problem)
    print(f"Model Response:\n{response}\n")
    print("-" * 40)


# ============================================================
# CELL 7: SAVE RESULTS
# ============================================================

results = {
    "gsm8k_accuracy": gsm8k_accuracy,
    "math_accuracy": math_accuracy,
    "model_path": MODEL_PATH,
}

results_file = "/content/drive/MyDrive/ncert_math_qwen_finetune/eval_results.json"
with open(results_file, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Results saved to {results_file}")
print(f"\nSummary:")
print(f"  - GSM8K Accuracy: {gsm8k_accuracy:.1f}%")
print(f"  - MATH Accuracy: {math_accuracy:.1f}%")
print(f"\n📊 What to look for:")
print(f"  ✓ GSM8K ≈ baseline or slightly ↑")
print(f"  ✓ MATH not degraded")
print(f"  ✓ NCERT style responses look good")

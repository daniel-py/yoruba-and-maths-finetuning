# ============================================================
# CELL 1: INSTALL DEPENDENCIES
# ============================================================

!pip install -q datasets huggingface_hub pymupdf python-docx tqdm

# ============================================================
# CELL 2: MOUNT GOOGLE DRIVE
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE_DIR = "/content/drive/MyDrive/ncert_math_dataset"
os.makedirs(DRIVE_DIR, exist_ok=True)
print(f"Output directory: {DRIVE_DIR}")


# ============================================================
# CELL 3: DOWNLOAD HUGGINGFACE MATH DATASETS
# ============================================================

from datasets import load_dataset
import random

print("📥 Loading NON-BENCHMARK math datasets from HuggingFace...")
print("   (Avoiding GSM8K/MATH to prevent benchmark contamination)\n")

# Orca-Math - Synthetic math word problems (NOT a benchmark)
orca_math = load_dataset("microsoft/orca-math-word-problems-200k", split="train")
print(f"✓ Orca-Math: {len(orca_math)} samples")

# MetaMathQA - Large-scale math QA (NOT used for evaluation)
meta_math = load_dataset("meta-math/MetaMathQA", split="train")
print(f"✓ MetaMathQA: {len(meta_math)} samples")

# Note: Removed GSM8K and MATH to avoid benchmark contamination
print(f"\n⚠️ GSM8K and MATH datasets excluded (eval benchmarks)")


# ============================================================
# CELL 4: FORMAT ALL DATASETS UNIFORMLY
# ============================================================

"""
Target format:
{
    "instruction": "Solve this problem step by step.",
    "input": "The problem statement...",
    "output": "Step 1: ... Step 2: ... Answer: ..."
}
"""

import re

def clean_text(text):
    """Clean and normalize text."""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ============================================================
# CANONICAL FORMAT - Same for ALL datasets
# ============================================================
# Prevents response-style fragmentation and verbosity drift

CANONICAL_INSTRUCTION = "Solve the following mathematics problem."

CANONICAL_RESPONSE_PREFIX = "Let's solve this step by step.\n\n"
CANONICAL_RESPONSE_SUFFIX = "\n\nTherefore, the final answer is: "

def format_canonical(question, solution):
    """Format any dataset into canonical format."""
    return {
        "instruction": CANONICAL_INSTRUCTION,
        "input": clean_text(question),
        "output": CANONICAL_RESPONSE_PREFIX + clean_text(solution)
    }

def format_orca_math(example):
    """Format Orca-Math dataset."""
    return format_canonical(
        example["question"],
        example["answer"]
    )

def format_meta_math(example):
    """Format MetaMathQA dataset."""
    query = example.get("query", "")
    response = example.get("response", "")
    
    if query and response:
        return format_canonical(query, response)
    return None

print("\n📝 Formatting datasets (CURRICULUM ORDER)...\n")

# ============================================================
# CURRICULUM LEARNING - Do NOT shuffle!
# Order: MetaMathQA → Orca-Math → NCERT (added later)
# ============================================================

curriculum_data = []

# STAGE 1: MetaMathQA - Learn math primitives (30k samples)
print("📐 Stage 1: MetaMathQA (math primitives)")
meta_sample = meta_math.select(range(min(30000, len(meta_math))))
meta_formatted = []
for ex in meta_sample:
    result = format_meta_math(ex)
    if result:
        meta_formatted.append(result)
curriculum_data.extend(meta_formatted)
print(f"   ✓ {len(meta_formatted)} samples\n")

# STAGE 2: Orca-Math - Refine reasoning (50k samples)
print("🧮 Stage 2: Orca-Math (refine reasoning)")
orca_sample = orca_math.select(range(min(50000, len(orca_math))))
orca_formatted = []
for ex in orca_sample:
    orca_formatted.append(format_orca_math(ex))
curriculum_data.extend(orca_formatted)
print(f"   ✓ {len(orca_formatted)} samples\n")

print(f"✅ Total base curriculum: {len(curriculum_data)} samples")
print("   (NCERT will be added as final 20-30% after extraction)\n")


# ============================================================
# CELL 5: (OPTIONAL) EXTRACT FROM NCERT FILES (.docx or .pdf)
# ============================================================
"""
Folder structure on Google Drive (supports .docx and .pdf):
/content/drive/MyDrive/ncert_files/
├── textbooks/       <- NCERT Math textbooks (Class 6-12 recommended)
└── exemplar/        <- NCERT Exemplar books (Class 6-12)

Note: .docx files provide MUCH better quality than PDFs!
"""

import fitz  # PyMuPDF for PDFs
from docx import Document  # python-docx for Word files
from pathlib import Path
import re

NCERT_TEXTBOOKS_DIR = "/content/drive/MyDrive/ncert_files/textbooks"
NCERT_EXEMPLAR_DIR = "/content/drive/MyDrive/ncert_files/exemplar"


# -------------------- File Reading Functions --------------------

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    doc = fitz.open(pdf_path)
    text_blocks = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            text_blocks.append(text)
    doc.close()
    return text_blocks


def extract_text_from_docx(docx_path):
    """Extract text from a Word document with structure preservation."""
    doc = Document(docx_path)
    text_blocks = []
    
    for para in doc.paragraphs:
        text = para.text.strip()
        
        # Skip empty paragraphs
        if not text:
            continue
        
        # Skip image placeholders
        if text.lower().startswith(('[image', 'image:', 'fig.')):
            continue
        
        # Add paragraph with heading info if available
        if para.style.name.startswith('Heading'):
            text_blocks.append(f"\n## {text}\n")
        else:
            text_blocks.append(text)
    
    return text_blocks


def read_file(file_path):
    """Auto-detect file type and extract text."""
    suffix = file_path.suffix.lower()
    
    if suffix == '.pdf':
        return extract_text_from_pdf(str(file_path))
    elif suffix in ['.docx', '.doc']:
        return extract_text_from_docx(str(file_path))
    else:
        print(f"  ⚠️ Unsupported file type: {suffix}")
        return []


# -------------------- Parsing Functions --------------------

def filter_quality(text):
    """Check if text is high quality (not garbled formulas or junk)."""
    if len(text) < 100:
        return False
    
    # Check for reasonable letter ratio
    alpha_ratio = sum(1 for c in text if c.isalpha()) / max(len(text), 1)
    if alpha_ratio < 0.35:  # More lenient for math content
        return False
    
    # Skip if too many special chars in a row (garbled formulas)
    if re.search(r'[^a-zA-Z0-9\s]{10,}', text):
        return False
    
    return True


def parse_ncert_textbook(text_blocks):
    """Parse NCERT textbooks - Extract worked examples and mathematical content."""
    samples = []
    
    for block in text_blocks:
        block = clean_text(block)
        
        # Basic quality filter (more lenient)
        if len(block) < 80:  # Reduced from 100
            continue
        
        # Skip blocks with very poor text quality
        alpha_ratio = sum(1 for c in block if c.isalpha()) / max(len(block), 1)
        if alpha_ratio < 0.30:  # More lenient (was 0.35)
            continue
        
        # Skip if too many special chars in a row (garbled formulas)
        if re.search(r'[^a-zA-Z0-9\s]{15,}', block):  # Increased threshold
            continue
        
        # KEEP: Worked examples (relaxed - no keyword requirement)
        if re.search(r'\b(Example|EXAMPLE|Example\s+\d+|SOLVED|Solution)\b', block):
            samples.append(format_canonical(
                question="",
                solution=block[:1500]
            ))
        
        # KEEP: Problems and exercises
        elif re.search(r'\b(Problem|PROBLEM|Exercise|Question\s+\d+)\b', block):
            if len(block) > 100:  # Only if substantial
                samples.append(format_canonical(
                    question="",
                    solution=block[:1500]
                ))
        
        # KEEP: Mathematical concepts with formulas/properties (new)
        elif re.search(r'\b(Theorem|Formula|Property|Proof|Derivation)\b', block, re.IGNORECASE):
            if len(block) > 100:  # Only if substantial
                samples.append(format_canonical(
                    question="",
                    solution=block[:1200]
                ))
    
    return samples


def parse_ncert_exemplar(text_blocks):
    """
    Parse NCERT Exemplar books - Extract problems, solutions, and Q&A content.
    Relaxed approach for PDF extraction.
    """
    samples = []
    
    # Try regex approach first for well-structured content
    full_text = "\n\n".join(text_blocks)
    full_text = clean_text(full_text)
    
    # Relaxed Q&A pattern (optional)
    pattern = r'(?:Question|Q\.?|Problem)\s*(\d+)[\.\:]?\s*(.*?)(?:Solution|Answer|Sol\.|Ans\.)?[\.\:]?\s*(.*?)(?=(?:Question|Q\.?|Problem)\s*\d+|$)'
    matches = re.findall(pattern, full_text, re.DOTALL | re.IGNORECASE)
    
    for q_num, question, solution in matches:
        question = clean_text(question)
        solution = clean_text(solution)
        
        # Very lenient - just need some content
        if len(question) > 20 and len(solution) > 30:
            samples.append(format_canonical(
                question=question[:800],
                solution=solution[:1500]
            ))
    
    # If regex didn't work well, fall back to block-by-block extraction
    # (same approach as textbooks)
    if len(samples) < 5:
        for block in text_blocks:
            block = clean_text(block)
            
            # Basic quality filter (lenient)
            if len(block) < 80:
                continue
            
            alpha_ratio = sum(1 for c in block if c.isalpha()) / max(len(block), 1)
            if alpha_ratio < 0.30:
                continue
            
            if re.search(r'[^a-zA-Z0-9\s]{15,}', block):
                continue
            
            # KEEP: Any mathematical content
            if re.search(r'\b(Example|Problem|Question|Exercise|Solution|Answer|Solve|Find|Calculate|Prove)\b', block, re.IGNORECASE):
                if len(block) > 100:  # Only if substantial
                    samples.append(format_canonical(
                        question="",
                        solution=block[:1500]
                    ))
    
    return samples


# -------------------- Process Files --------------------

print("\n" + "="*60)
print("📚 EXTRACTING NCERT CONTENT")
print("="*60 + "\n")

# Process NCERT Textbooks
textbook_samples = []
if os.path.exists(NCERT_TEXTBOOKS_DIR):
    all_files = list(Path(NCERT_TEXTBOOKS_DIR).rglob("**/*"))
    files = [f for f in all_files if f.is_file() and f.suffix.lower() in ['.pdf', '.docx', '.doc']]
    
    print(f"📚 Found {len(files)} NCERT textbook files in {NCERT_TEXTBOOKS_DIR}")
    
    for file_path in sorted(files):
        try:
            text_blocks = read_file(file_path)
            samples = parse_ncert_textbook(text_blocks)
            textbook_samples.extend(samples)
            print(f"  ✓ {file_path.name}: {len(samples)} samples")
        except Exception as e:
            print(f"  ✗ {file_path.name}: {e}")
    
    curriculum_data.extend(textbook_samples)
    print(f"\n✅ Added {len(textbook_samples)} textbook samples\n")
else:
    print(f"⚠️ Textbooks directory not found: {NCERT_TEXTBOOKS_DIR}\n")


# Process NCERT Exemplar Books
exemplar_samples = []
if os.path.exists(NCERT_EXEMPLAR_DIR):
    all_files = list(Path(NCERT_EXEMPLAR_DIR).rglob("**/*"))
    files = [f for f in all_files if f.is_file() and f.suffix.lower() in ['.pdf', '.docx', '.doc']]
    
    print(f"📖 Found {len(files)} NCERT Exemplar files in {NCERT_EXEMPLAR_DIR}")
    
    for file_path in sorted(files):
        try:
            text_blocks = read_file(file_path)
            samples = parse_ncert_exemplar(text_blocks)
            exemplar_samples.extend(samples)
            print(f"  ✓ {file_path.name}: {len(samples)} samples")
        except Exception as e:
            print(f"  ✗ {file_path.name}: {e}")
    
    curriculum_data.extend(exemplar_samples)
    print(f"\n✅ Added {len(exemplar_samples)} Exemplar samples\n")
else:
    print(f"⚠️ Exemplar directory not found: {NCERT_EXEMPLAR_DIR}\n")


# ============================================================
# STAGE 3: NCERT - Final 20-30% (Curriculum Learning)
# ============================================================

ncert_total = len(textbook_samples) + len(exemplar_samples)

if ncert_total == 0:
    print("="*60)
    print("ℹ️ NO NCERT FILES - Curriculum: MetaMath → Orca only")
    print("="*60)
    print("\n📁 To add NCERT (recommended as final curriculum stage):")
    print("1. Create folders:")
    print("   /content/drive/MyDrive/ncert_files/textbooks/")
    print("   /content/drive/MyDrive/ncert_files/exemplar/")
    print("\n2. Upload .docx files (Class 6-12)")
    print("\n3. Re-run this cell")
    print("="*60)
    
    final_data = curriculum_data  # No NCERT
    
else:
    print("="*60)
    print(f"📚 Stage 3: NCERT (adapt to curriculum style)")
    print("="*60)
    
    ncert_all = textbook_samples + exemplar_samples
    print(f"\nOriginal NCERT samples: {len(ncert_all)}")
    
    # Calculate upsampling to make NCERT ~25% of total
    base_samples = len(curriculum_data)
    target_ncert_ratio = 0.25  # 25% of final dataset
    target_total = base_samples / (1 - target_ncert_ratio)
    target_ncert = int(target_total * target_ncert_ratio)
    
    upsample_factor = max(1, int(target_ncert / len(ncert_all)))
    upsampled_ncert = ncert_all * upsample_factor
    
    # STAGE 3: Append NCERT at the end (curriculum learning)
    final_data = curriculum_data + upsampled_ncert
    
    print(f"Upsampled ×{upsample_factor}: {len(upsampled_ncert)} NCERT samples")
    print(f"NCERT ratio: {len(upsampled_ncert)/len(final_data)*100:.1f}%")
    print(f"\n✅ Total curriculum dataset: {len(final_data)} samples")
    print(f"   Order: MetaMath → Orca → NCERT")
    print("="*60)


# ============================================================
# CELL 6: DEDUPLICATE AND SAVE DATASET
# ============================================================

import json

print(f"\n📊 Total raw samples: {len(final_data)}")

# Remove duplicates based on input similarity
seen_inputs = set()
cleaned_data = []

for item in final_data:
    # Create a key from the first 100 chars of input + output
    key = (item["input"][:100] + item["output"][:100]).lower()
    if key not in seen_inputs:
        seen_inputs.add(key)
        cleaned_data.append(item)

# Filter out very short outputs (no reasoning)
cleaned_data = [x for x in cleaned_data if len(x["output"]) > 50]

# DO NOT SHUFFLE - Preserve curriculum order!
print(f"\n⚠️ Preserving curriculum order (NO shuffle)")
print(f"After deduplication: {len(cleaned_data)} samples")

# Save to JSONL
OUTPUT_FILE = f"{DRIVE_DIR}/ncert_math_combined.jsonl"
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for item in cleaned_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✓ Dataset saved to: {OUTPUT_FILE}")


# ============================================================
# CELL 7: PREVIEW SAMPLES
# ============================================================

print("\n" + "="*60)
print("SAMPLE PREVIEW")
print("="*60)

for i, sample in enumerate(random.sample(cleaned_data, min(5, len(cleaned_data)))):
    print(f"\n--- Sample {i+1} ---")
    print(f"INSTRUCTION: {sample['instruction']}")
    print(f"INPUT: {sample['input'][:200]}...")
    print(f"OUTPUT: {sample['output'][:300]}...")


# ============================================================
# CELL 8: (OPTIONAL) UPLOAD TO HUGGINGFACE HUB
# ============================================================

# Uncomment and run if you want to upload to HuggingFace

# from huggingface_hub import HfApi, login
# from datasets import Dataset
# 
# login()  # Will prompt for token
# 
# hf_dataset = Dataset.from_list(cleaned_data)
# hf_dataset.push_to_hub("YOUR_USERNAME/ncert-math-combined")
# print("✓ Uploaded to HuggingFace Hub")

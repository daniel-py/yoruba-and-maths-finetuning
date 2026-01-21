!pip install -q wikipedia-api datasets tqdm huggingface_hub requests

import wikipediaapi
import requests
import re
import json
import random
import time
from tqdm import tqdm
from datasets import load_dataset, Dataset


wiki = wikipediaapi.Wikipedia(
    language="yo",
    extract_format=wikipediaapi.ExtractFormat.WIKI,
    user_agent="ColabWikipediaApp/1.0" # Added user_agent
)


def get_random_titles(count=10, max_retries=3):
    """Fetch random page titles using MediaWiki API directly with retry logic."""
    url = "https://yo.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "random",
        "rnnamespace": 0,  # Main namespace only
        "rnlimit": count,
        "format": "json"
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.get(
                url, 
                params=params, 
                headers={"User-Agent": "ColabWikipediaApp/1.0"},
                timeout=10
            )
            
            # Check for HTTP errors
            if response.status_code != 200:
                print(f"HTTP {response.status_code}, retrying...")
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            
            # Check for empty response
            if not response.text:
                print(f"Empty response, retrying...")
                time.sleep(2 ** attempt)
                continue
                
            data = response.json()
            return [page["title"] for page in data["query"]["random"]]
            
        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            print(f"Attempt {attempt + 1}/{max_retries} failed: {e}")
            time.sleep(2 ** attempt)
    
    return []  # Return empty list if all retries fail


def clean_text(text):
    text = re.sub(r"\[[0-9]+\]", "", text)      # remove references
    text = re.sub(r"\s+", " ", text)            # normalize whitespace
    text = text.strip()
    return text

# Garbage patterns to filter out
GARBAGE_PATTERNS = [
    "http", "www.", "|", "{", "}",
    "↑", "Jump up", "Archived", "Wayback Machine",
    "Retrieved", "ISBN", "ISSN", "doi:", "pmid:", "==",
    "Àwọn ìtọ́kasí",  # "References" in Yoruba
    "Ìtọ́kasí",  # "Reference"
    "Àwọn àjọlọ́pọ̀",  # "External links"
    ".jpg", ".png", ".gif", ".svg",  # Image filenames
    "[[]", "]]",  # Broken wiki markup
]

def is_valid_paragraph(text):
    """Check if a paragraph is valid content (not garbage)."""
    if len(text) < 100:
        return False
    
    # Check for garbage patterns
    text_lower = text.lower()
    for pattern in GARBAGE_PATTERNS:
        if pattern.lower() in text_lower:
            return False
    
    # Filter out paragraphs that are mostly numbers/punctuation
    alpha_chars = sum(1 for c in text if c.isalpha())
    if alpha_chars < len(text) * 0.5:  # Less than 50% letters
        return False
    
    return True


# Varied instruction templates for better fine-tuning
QUESTION_TEMPLATES = [
    "Kí ni {title}?",
    "Ṣe àlàyé {title} fún mi.",
    "Sọ fún mi nípa {title}.",
    "Kí ló yẹ kí n mọ̀ nípa {title}?",
    "Fi {title} hàn mí.",
    "Ṣàlàyé ohun tí {title} jẹ́.",
    "Kí ni ìtumọ̀ {title}?",
    "Jọ̀wọ́ sọ nípa {title}.",
    "Kí ni àwọn ohun pàtàkì nípa {title}?",
]

SECTION_TEMPLATES = [
    "Ṣàlàyé {section} nínú {title}.",
    "Kí ni {section} nípa {title}?",
    "Sọ fún mi nípa {section} ti {title}.",
    "Fi {section} hàn mí nínú {title}.",
    "Kí ló wà ní {section} nípa {title}?",
    "Ṣe àlàyé {section} fún {title}.",
    "Jọ̀wọ́ sọ nípa {section} ti {title}.",
]

def generate_instruction(title, section):
    """Generate varied instructions to prevent template overfitting."""
    if section:
        template = random.choice(SECTION_TEMPLATES)
        return template.format(section=section, title=title)
    else:
        template = random.choice(QUESTION_TEMPLATES)
        return template.format(title=title)


def build_dataset(target_samples=5000):
    """Fetch pages and generate samples on the fly until target is reached."""
    dataset = []
    fetched_titles = set()
    consecutive_failures = 0
    
    # We use a progress bar for samples, not pages
    with tqdm(total=target_samples, desc="Collecting samples") as pbar:
        while len(dataset) < target_samples:
            try:
                # 1. Fetch batch of random titles
                random_titles = get_random_titles(10)
                
                if not random_titles:
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        print(f"\nToo many failures. Stopping with {len(dataset)} samples.")
                        break
                    time.sleep(2)
                    continue
                
                consecutive_failures = 0
                
                # 2. Process each page immediately
                for title in random_titles:
                    if title in fetched_titles:
                        continue
                        
                    fetched_titles.add(title)
                    
                    # Fetch page content
                    page = wiki.page(title)
                    time.sleep(0.3) # Rate limit
                    
                    if not page.exists():
                        continue

                    # --- Extract Samples from Page ---
                    page_samples = []
                    
                    # A. Main Summary
                    summary = clean_text(page.summary)
                    if is_valid_paragraph(summary):
                        page_samples.append({
                            "instruction": generate_instruction(title, None),
                            "input": "",
                            "output": summary
                        })

                    # B. Sections
                    for section in page.sections:
                        section_title = section.title
                        paragraphs = section.text.split("\n")
                        
                        for p in paragraphs:
                            p = clean_text(p)
                            if is_valid_paragraph(p):
                                page_samples.append({
                                    "instruction": generate_instruction(title, section_title),
                                    "input": "",
                                    "output": p
                                })
                    
                    # Add valid samples to main dataset
                    for sample in page_samples:
                        if len(dataset) < target_samples:
                            dataset.append(sample)
                            pbar.update(1)
                        else:
                            break
                    
                    if len(dataset) >= target_samples:
                        break
                
                # Rate limit between batches
                time.sleep(1)
                        
            except Exception as e:
                print(f"Error in collection loop: {e}")
                time.sleep(2)
                continue
                
    return dataset


# ============================================================
# CELL 2: RUN THIS AFTER THE ABOVE CELL COMPLETES
# ============================================================

# Run the optimized collector
dataset = build_dataset(target_samples=5000)
print(f"Collected {len(dataset)} samples.")


seen = set()
cleaned_dataset = []

for item in dataset:
    key = item["instruction"] + item["output"][:80]
    if key not in seen:
        seen.add(key)
        cleaned_dataset.append(item)

random.shuffle(cleaned_dataset)

print(f"Final cleaned samples: {len(cleaned_dataset)}")


for sample in random.sample(cleaned_dataset, 5):
    print("\nINSTRUCTION:", sample["instruction"])
    print("OUTPUT:", sample["output"][:300], "...")


OUTPUT_FILE = "yoruba_academic_wikipedia_qa.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for row in cleaned_dataset:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"Saved dataset to {OUTPUT_FILE}")
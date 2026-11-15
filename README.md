# Fine-tuning language models for Yoruba and for step-by-step maths

Two independent projects by Daniel Oluremi, January 2026, run on Google Colab with Unsloth. The scripts are the Colab cells saved as files; the `.ipynb` files are the original notebooks where one was kept.

## yoruba-qwen/

A question-answering dataset built from Yoruba Wikipedia, and a Qwen2.5-1.5B fine-tune on it.

- `build_dataset.py`: pulls random articles from yo.wikipedia.org through the MediaWiki API, cleans the summary and section paragraphs (references, markup, image names and short or number-heavy paragraphs removed), pairs each paragraph with a Yoruba question (from 9 page-level and 7 section-level templates in this script; some questions in the published set were written by a language model or by hand), removes duplicates and writes `yoruba_academic_wikipedia_qa.jsonl`. The result is published at https://huggingface.co/datasets/Remithefirst/yoruba-academic-wikipedia-qa (4,998 rows).
- `train.py`: LoRA fine-tune of `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` on that dataset. Rank 16, alpha 16, dropout 0.05, all attention and MLP projections, 4-bit base, sequence length 1,024, batch 2 x 8 accumulation, 1,000 steps, learning rate 2e-4 with cosine decay and 50 warm-up steps, AdamW 8-bit, seed 42. No benchmark evaluation was run for this model; the script ends with a sample generation. The adapter was not kept.

## ncert-maths-qwen/

A maths-tutoring dataset and a Qwen2.5-Math-1.5B fine-tune, with the evaluation held out from training.

- `ncert_math_dataset.py` / `.ipynb` and `math_dataset.py`: build the training set from Orca-Math (`microsoft/orca-math-word-problems-200k`), MetaMathQA and NCERT textbooks and exemplar books parsed from `.docx` and `.pdf`. GSM8K and MATH are deliberately left out of training so they can serve as clean benchmarks.
- `math_model_training.py` / `.ipynb`: LoRA fine-tune of `unsloth/Qwen2.5-Math-1.5B-Instruct-bnb-4bit`, rank 32, learning rate 1e-4, sequence length 2,048. The adapter was saved to Google Drive and has not been published.
- `baseline_evaluation.py`: the base model on the GSM8K test set, zero-shot, before fine-tuning.
- `math_model_evaluation.py`: the fine-tuned model on held-out NCERT problems, the GSM8K test set and the MATH test set, zero-shot.
- `debug_evaluation.py`: checks on the answer-extraction step.

The scores from the two evaluation runs were kept in Colab and Google Drive at the time and are not recorded in this repository.

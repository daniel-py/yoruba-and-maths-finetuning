---
license: cc-by-sa-4.0
language:
- yo
task_categories:
- question-answering
- text-generation
size_categories:
- 1K<n<10K
pretty_name: Yoruba Academic Wikipedia QA
---

# Yoruba Academic Wikipedia QA

4,998 instruction-style question and answer pairs in Yoruba, with tone marks, built from Yoruba Wikipedia in January 2026. Made for instruction tuning and for studying language models in a low-resource language.

## How it was built

1. Random articles were drawn from yo.wikipedia.org through the MediaWiki API (main namespace only).
2. Each article's summary and each paragraph of each section were taken as candidate answers.
3. Cleaning: reference markers such as [3] removed; whitespace normalised; paragraphs under 100 characters dropped; paragraphs containing URLs, wiki markup, image file names, reference or external-link headings, ISBN/DOI strings and similar removed; paragraphs with fewer than 50% letters dropped.
4. Each remaining paragraph was paired with a question in Yoruba. The questions were made three ways: from 16 templates in the build script (9 for a whole article, for example "Sọ fún mi nípa {title}.", and 7 for a section, for example "Ṣàlàyé {section} nínú {title}."), by a language model, and by hand. The share of each is not recorded.
5. Exact duplicates (same question and same first 80 characters of answer) were removed and the rows shuffled.

The build script is `build_dataset.py` in this repository.

## Fields

- `instruction`: the question, in Yoruba
- `input`: always empty
- `output`: the answer, one paragraph of Wikipedia text in Yoruba

One file, `yoruba_academic_wikipedia_qa.jsonl`, 2.9 MB. No train/validation/test split is provided.

## Limitations

- Most questions are short and formulaic. A template question can read oddly when the section title repeats the article title.
- An answer is one paragraph taken on its own. A paragraph from the middle of a section may assume context from earlier in the article.
- Topics follow Yoruba Wikipedia's coverage, which leans towards biographies and places and includes many non-Yoruba subjects.
- Tone marks are as written by Wikipedia editors and are not consistent across articles.
- The pairs have not been systematically reviewed.

## Use so far

Used in January 2026 to fine-tune Qwen2.5-1.5B-Instruct with LoRA (rank 16, 1,000 steps) as a first experiment. That model was not benchmarked and the adapter was not kept.

## Licence and attribution

The text is from Yoruba Wikipedia and is released under the same licence, CC BY-SA 4.0. Attribution: Wikipedia contributors, yo.wikipedia.org. Dataset assembled by Daniel Oluremi (Remithefirst).

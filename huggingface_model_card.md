---
language: en
license: mit
base_model: FacebookAI/roberta-base
pipeline_tag: text-classification
library_name: transformers
datasets:
- coastalcph/lex_glue
metrics:
- f1
tags:
- legal
- terms-of-service
- multi-label-classification
- onnx
- transformers.js
---

# Policy Reader: RoBERTa for unfair clause detection in Terms of Service

RoBERTa-base fine-tuned to detect 8 types of potentially unfair clauses in English Terms of Service. It works one sentence at a time, and a sentence can have several labels or none.

- **Live app (runs in the browser):** https://layanalshedokhi.github.io/policy-reader-NLP/
- **Code, experiments and error analysis:** https://github.com/layanalshedokhi/policy-reader-NLP

## Labels

Limitation of liability, unilateral termination, unilateral change, content removal, contract by using, choice of law, jurisdiction, arbitration.

## Results

Test set of UNFAIR-ToS (1,607 sentences), with a separate cutoff per label tuned on the validation set:

| Version | Micro-F1 | Macro-F1 | Precision (micro) | Recall (micro) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.720 | 0.743 | 0.64 | 0.82 |
| **This model (PyTorch)** | **0.755** | **0.775** | 0.741 | 0.769 |
| This model (ONNX, 8-bit, 126 MB) | 0.751 | 0.762 | 0.749 | 0.753 |

The model was selected on validation macro-F1. A fine-tuned Legal-BERT was effectively tied with it on validation (0.770 vs. 0.778) and scored higher on the test set (0.810 macro-F1).

## How to use

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "LayanSh1/policy-reader-roberta"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()

# The training text is lowercase, with spaces around punctuation
text = "we may terminate your account at any time without notice ."
with torch.no_grad():
    probs = torch.sigmoid(model(**tokenizer(text, return_tensors="pt")).logits)[0]

for i, p in enumerate(probs):
    print(f"{model.config.id2label[i]:<25} {p.item():.2f}")
```

Use a sigmoid, not a softmax, because the labels are independent. The tuned cutoffs used for the scores above are in `thresholds.json`. The app uses `app_thresholds.json`, where the cutoff for *Contract by using* is lowered from 0.90 to 0.50.

## Training

- **Data:** UNFAIR-ToS from LexGLUE (5,532 training, 2,275 validation and 1,607 test sentences). About 11% of sentences are unfair.
- **Settings:** up to 5 epochs with early stopping, learning rate 2e-5, batch size 16, weight decay 0.01, binary cross-entropy loss.

## Limitations

- It recognizes typical wording, not legal reasoning, so a clause with a fair justification can still be flagged.
- It finds about 3 in 4 unfair clauses, so some are missed.
- Some labels are rare: arbitration has only 7 test sentences, so its score is uncertain.
- It was trained on English consumer Terms of Service, with categories based on EU consumer law.
- **This is not legal advice.**

## Author

Layan Alshedokhi, Tuwaiq Academy (2026)

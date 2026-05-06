# Transformers Library Examples with Hugging Face

A hands-on NLP and Deep Learning project exploring the **Hugging Face Transformers** ecosystem using Python and PyTorch.

This repository demonstrates how to use pretrained transformer models for:

- Sentiment Analysis
- Zero-Shot Classification
- Image Classification
- Tokenization
- Model Inspection
- Sequence Classification
- Transformer Configuration Analysis

The goal of this project is to build practical understanding of how transformer-based models work internally and how they can be used in real-world AI applications.

---

# Project Overview

This notebook explores the Hugging Face `transformers` library through multiple real NLP and computer vision tasks.

The project demonstrates:

- Using pretrained transformer pipelines
- Running inference with state-of-the-art NLP models
- Understanding tokenization
- Working with logits and probabilities
- Exploring transformer model architecture
- Using zero-shot learning
- Applying image classification models
- Inspecting transformer configurations

This project combines both **high-level APIs** and **low-level transformer internals**.

---

# Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Jupyter Notebook
- NumPy

---

# Project Structure

```text
transformers-library-examples/
│
├── transformers_library.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Features Implemented

## 1. Sentiment Analysis Pipeline

The project uses Hugging Face pipelines for sentiment classification.

```python
from transformers import pipeline

pipe = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)
```

Example predictions:

```text
Positive Sentiment
Negative Sentiment
Neutral Sentiment
```

The notebook demonstrates both:

- Single text inference
- Batch inference

---

## 2. Zero-Shot Classification

The project implements zero-shot classification using:

```python
MoritzLaurer/deberta-v3-large-zeroshot-v2.0
```

This allows the model to classify text into labels that were never explicitly trained beforehand.

Example categories:

```text
politics
economy
environment
entertainment
```

This demonstrates the flexibility of transformer-based reasoning.

---

## 3. Image Classification

The notebook also explores computer vision pipelines.

```python
image_classifier = pipeline("image-classification")
```

An example image (`llama.jpg`) is classified successfully using pretrained vision transformers.

This demonstrates how the Transformers library supports both:

- NLP tasks
- Vision tasks

inside the same ecosystem.

---

## 4. Tokenization Internals

The project explores how tokenizers work internally.

Implemented operations include:

- Encoding text
- Converting tokens to IDs
- Converting IDs back to tokens
- Vocabulary inspection
- Adding custom tokens

Example:

```python
tokenizer.convert_tokens_to_ids(new_tokens)
```

This section demonstrates the importance of tokenization in transformer architectures.

---

## 5. Adding New Tokens

Custom vocabulary tokens are added dynamically:

```python
new_tokens = [
    "whaleshark",
    "unicorn"
]

tokenizer.add_tokens(new_tokens)
```

The notebook then verifies:

- New vocabulary IDs
- Vocabulary size updates

---

## 6. Transformer Model Inspection

The notebook loads and inspects pretrained transformer models directly.

```python
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
```

The project examines:

- Embedding layers
- Attention layers
- Feed-forward blocks
- Layer normalization
- Transformer encoder structure

This provides deeper understanding of transformer internals beyond pipeline usage.

---

## 7. Working with Logits and Probabilities

The notebook manually extracts model outputs:

```python
output.logits
```

Then converts logits into probabilities using PyTorch:

```python
torch.softmax(scores, dim=0)
```

This demonstrates how classification probabilities are produced internally.

---

## 8. Transformer Configuration Analysis

The project uses:

```python
AutoConfig.from_pretrained()
```

to inspect transformer configuration settings such as:

- Hidden size
- Dropout probability
- Number of labels
- Attention configuration
- Architecture type
- Token IDs

This section helps explain how pretrained models are structured.

---

# Example Tasks Performed

## Sentiment Analysis

Input:

```text
"I'm really excited about using Hugging Face to run AI models!"
```

Prediction:

```text
positive
```

---

## Zero-Shot Classification

Input:

```text
"Angela Merkel is a politician in Germany and leader of the CDU"
```

Predicted category:

```text
politics
```

---

## Image Classification

Input image:

```text
llama.jpg
```

Prediction:

```text
llama
```

---

# Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

# How to Run

## 1. Clone the repository

```bash
git clone https://github.com/mhditani/transformers-library-examples.git
cd transformers-library-examples
```

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
transformers_library.ipynb
```

and run the notebook cells sequentially.

---

# Learning Outcomes

Through this project, I practiced:

- Using Hugging Face transformer pipelines
- Running inference with pretrained models
- Understanding tokenization mechanics
- Working with logits and probabilities
- Exploring transformer architectures
- Applying zero-shot learning
- Using transformer models for NLP and vision tasks
- Understanding transformer configurations and embeddings

---

# Why This Project Matters

Transformer models are the foundation of modern AI systems including:

- ChatGPT
- Claude
- Gemini
- Llama
- BERT
- RoBERTa

This project demonstrates practical experience working with transformer architectures and Hugging Face tooling — skills widely used in modern AI and machine learning engineering roles.

---

# Future Improvements

Potential future improvements include:

- Fine-tuning transformer models
- Adding text generation examples
- Named Entity Recognition (NER)
- Question Answering systems
- Summarization pipelines
- GPU acceleration
- Streamlit or Gradio deployment
- Training custom tokenizers

---

# Author

Created by Mohammad Itani

from transformers import BertForSequenceClassification, BertTokenizer, Trainer, TrainingArguments
from datasets import Dataset
import torch

# Load pre-trained model and tokenizer
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Create your dataset (positive, negative, neutral)
def tokenize_function(examples):
    return tokenizer(examples['text'], truncation=True, padding=True)

# Fine-tune on movie reviews or Twitter data
# Measure: accuracy, F1-score, confusion matrix

from transformers import BertForTokenClassification, BertTokenizer
import torch

# Load NER model
model = BertForTokenClassification.from_pretrained('dbmdz/bert-large-cased-finetuned-conll03-english')
tokenizer = BertTokenizer.from_pretrained('bert-base-cased')

def extract_entities(text):
    tokens = tokenizer.tokenize(text)
    inputs = tokenizer(text, return_tensors='pt')
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    predictions = torch.argmax(outputs.logits, dim=2)
    
    # Map predictions to labels
    labels = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']
    
    tokens_with_labels = []
    for token, prediction in zip(tokens, predictions[0]):
        if token.startswith('##'):
            continue
        tokens_with_labels.append((token, labels[prediction]))
    
    return tokens_with_labels

# Test with news articles or Wikipedia text
text = "Apple Inc. was founded by Steve Jobs in Cupertino, California."
entities = extract_entities(text)
print(entities)

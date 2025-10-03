from transformers import BertTokenizer

# Load the tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Experiment with different texts
texts = [
    "The quick brown fox jumps over the lazy dog",
    "Antidisestablishmentarianism is a long word",
    "COVID-19 pandemic changed everything in 2020"
]

for text in texts:
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    print(f"Original: {text}")
    print(f"Tokens: {tokens}")
    print(f"Token IDs: {token_ids}")
    print("---")

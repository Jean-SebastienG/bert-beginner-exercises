from transformers import BertForQuestionAnswering, BertTokenizer
import torch

model = BertForQuestionAnswering.from_pretrained('bert-large-uncased-whole-word-masking-finetuned-squad')
tokenizer = BertTokenizer.from_pretrained('bert-large-uncased-whole-word-masking-finetuned-squad')

def answer_question(question, context):
    inputs = tokenizer(question, context, return_tensors='pt')
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    start_scores = outputs.start_logits
    end_scores = outputs.end_logits
    
    # Find the tokens with the highest start and end scores
    start_index = torch.argmax(start_scores)
    end_index = torch.argmax(end_scores)
    
    # Convert back to text
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    answer = tokenizer.convert_tokens_to_string(tokens[start_index:end_index+1])
    
    return answer

# Test with complex passages
context = """
BERT (Bidirectional Encoder Representations from Transformers) was introduced by Google in 2018. 
It revolutionized NLP by using bidirectional training of transformers, unlike previous models that 
were unidirectional. BERT achieved state-of-the-art results on eleven NLP tasks.
"""

question = "When was BERT introduced?"
print(answer_question(question, context))

from config import *

from transformers import AutoTokenizer,AutoModel
tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR)
model = AutoModel.from_pretrained(BERT_MODEL_DIR)
print(model)
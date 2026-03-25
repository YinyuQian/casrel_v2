from config import *
from utils import *
from model import *
from transformers import BertTokenizerFast

if __name__ == '__main__':
    text = ''
    tokenizer = BertTokenizerFast.from_pretrained(BERT_MODEL_NAME)
    tokenized = tokenizer(text, return_offsets_mapping=True)
    info = {}
    info['input_ids'] = tokenized['input_ids']
    info['mask'] = tokenized['attention_mask']
    info['offsets_mapping'] = tokenized['offsets_mapping']

    input_ids = torch.tensor([info['input_ids']]).to(DEVICE)
    batch_mask = torch.tensor([info['mask']]).to(DEVICE)

    model = torch.load(MODEL_DIR + 'model.pth',map_location=DEVICE)

    encoded_text = model.get_encoded_text(input_ids, batch_mask)
    pre_sub_head, pre_sub_tail = model.get_subs(encoded_text)

    sub_head_ids = torch.where(pre_sub_head[0] > SUB_HEAD_BAR)[0]
    sub_tail_ids = torch.where(pre_sub_tail[0] > SUB_TAIL_BAR)[0]
    mask = batch_mask[0]
    encoded_text = encoded_text[0]

    offsets_mapping = info['offsets_mapping']

    pre_triple_item = get_triple_list(sub_head_ids, sub_tail_ids, model,\
        encoded_text, text, mask, offsets_mapping)
    
    print(text)
    print(pre_triple_item)

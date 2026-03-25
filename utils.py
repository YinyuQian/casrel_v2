# 工具模块，辅助函数和公共类放入
import torch.utils.data as data
import pandas as pd
import random
from config import *
import json
from transformers import BertTokenizer

def get_rel():
    df = pd.read_csv(REL_PATH, names=['triple', 'id'])
    id2rel = {}
    rel2id = {}
    for _, row in df.iterrows():
        triple_str = row['triple']
        triple = eval(triple_str)  # 解析字符串为元组
        id2rel[row['id']] = triple
        rel2id[triple] = row['id']
    return id2rel, rel2id  # 返回 id->triple 和 triple->id

#  dataset定义方式，torch.utils.data.Dataset父类没有提供getitem的具体实现

class Dataset(data.Dataset):
    def __init__(self, type='train'):
        super().__init__()          # 调用父类data.Dataset的初始化方法
        _,self.rel2id = get_rel()  #加载关系表，得到关系列表和关系字典
        if type == 'train':
            file_path = TRAIN_PATH
        elif type == 'test':
            file_path = TEST_PATH
        elif type == 'dev':
            file_path = DEV_PATH
        with open(file_path, encoding='utf-8') as f:
            self.lines = f.readlines()
        #加载bert
        self.tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, index):
        line = self.lines[index]
        info = json.loads(line)
        tokenized = self.tokenizer(info['text'], return_offsets_mapping=True)
        info['input_ids']= tokenized['input_ids']
        info['offset_mapping'] = tokenized['offset_mapping']
        return self.parse_json(info)
        
    
    #  解析json文件，生成带实体首尾位置的标签
    def parse_json(self, info):
        text = info['text']
        input_ids = info['input_ids']
        dict = {
            'text': text,
            'input_ids': input_ids,
            'offset_mapping': info['offset_mapping'],
            'sub_head_ids': [],
            'sub_tail_ids': [],
            'triple_list': [],
            'triple_id_list': []
        }
    
        for spo in info['spo_list']:
            subject = spo['subject']
            object = spo['object']['@value']
            predicate = spo['predicate']
            dict['triple_list'].append((subject, predicate, object))
            #计算subject实体位置
            tokenized = self.tokenizer(subject, add_special_tokens=False)
            sub_token = tokenized['input_ids']
            sub_pos_id = self.get_pos_ids(input_ids, sub_token)
            if not sub_pos_id:
                continue
            sub_head_id, sub_tail_id = sub_pos_id
            # 计算object实体位置
            tokenized = self.tokenizer(object, add_special_tokens=False)
            obj_token = tokenized['input_ids']
            obj_pos_id = self.get_pos_ids(input_ids, obj_token)
            if not obj_pos_id:
                continue
            obj_head_id, obj_tail_id = obj_pos_id
            #数据组装
            dict['sub_head_ids'].append(sub_head_id)
            dict['sub_tail_ids'].append(sub_tail_id)
            dict['triple_id_list'].append((
                [sub_head_id, sub_tail_id],
                self.rel2id[(spo['subject_type'], spo['predicate'], spo['object_type']['@value'])],
                [obj_head_id, obj_tail_id],
                ))
        return dict
    
    def get_pos_ids(self, source, element):   #element为token,source为完整句子token id列表
        for head_id in range(len(source)):  #head_id为起始索引
            tail_id = head_id + len(element)   #tail_id为结束索引
            if source[head_id:tail_id] == element:
                return head_id, tail_id-1
    def collate_fn(self,batch):
        #  为了保证输出矩阵，先将句子长度填充相等
        batch.sort(key=lambda x: len(x['input_ids']), reverse=True)  # 按照句子长度降序排序
        max_len = len(batch[0]['input_ids'])
        #  定义需要的参数
        batch_text = {
            'text':[],
            'input_ids':[],
            'offset_mapping': [],
            'triple_list': [],
        }
        batch_mask=[]
        batch_sub={
            'head_seq': [],
            'tail_seq': [],
        }
        batch_sub_rnd = {
            'head_seq': [],
            'tail_seq': [],
        }
        batch_obj_rel = {
            'head_mx': [],
            'tail_mx': [],
        }
        # 填充空白内容
        for item in batch:
            input_ids = item['input_ids']
            item_len = len(input_ids)
            pad_len = max_len - item_len
            input_ids = input_ids + [0] * pad_len
            mask = [1] * item_len + [0] * pad_len

            # 填充subject位置
            sub_heads_seq = multihot(max_len,item['sub_head_ids'])
            sub_tails_seq = multihot( max_len,item['sub_tail_ids'])  

            #  随机取一个sub
            if  len(item['sub_head_ids'])==0:
                continue
            sub_rnd = random.choice(item['triple_id_list'])[0]
            sub_rnd_head_seq = multihot(max_len, [sub_rnd[0]])
            sub_rnd_tail_seq = multihot(max_len, [sub_rnd[1]])

            # 根据sub计算rel矩阵,关系数是列
            obj_head_mx = [[0] * REL_SIZE for _ in range(max_len)]
            obj_tail_mx = [[0] * REL_SIZE for _ in range(max_len)]

            for triple in item['triple_id_list']:
                rel_id = triple[1]
                head_id, tail_id = triple[2]
                if triple[0] == sub_rnd:
                    if head_id >= max_len or tail_id >= max_len:
                        continue  # 跳过超出当前 batch 最大长度的实体位置
                    obj_head_mx[head_id][rel_id] = 1
                    obj_tail_mx[tail_id][rel_id] = 1
            # 组装batch,装入前文定义的空内容
            batch_text['text'].append(item['text'])
            batch_text['input_ids'].append(input_ids)
            batch_text['offset_mapping'].append(item['offset_mapping'])
            batch_text['triple_list'].append(item['triple_list'])
            batch_mask.append(mask)
            batch_sub['head_seq'].append(sub_heads_seq)
            batch_sub['tail_seq'].append(sub_tails_seq)
            batch_sub_rnd['head_seq'].append(sub_rnd_head_seq)
            batch_sub_rnd['tail_seq'].append(sub_rnd_tail_seq)
            batch_obj_rel['head_mx'].append(obj_head_mx)
            batch_obj_rel['tail_mx'].append(obj_tail_mx)

        return batch_mask,(batch_text,batch_sub_rnd),(batch_sub,batch_obj_rel)

#  生成长度为length，hot_pos位置为1，其他位置为0的多热编码
def multihot(length, hot_pos):
    return [1 if i in hot_pos else 0 for i in range(length)]


# 计算关系三元组
def get_triple_list(sub_head_ids, sub_tail_ids, model, encoded_text, text, mask, offset_mapping):
    id2rel, _ = get_rel()
    triple_list = []
    for sub_head_id in sub_head_ids:
        sub_tail_ids = sub_tail_ids[sub_tail_ids >= sub_head_id]
        if len(sub_tail_ids) == 0:
            continue
        sub_tail_id = sub_tail_ids[0]
        if mask[sub_head_id] == 0 or mask[sub_tail_id] == 0:
            continue

        # 根据位置信息反推出sub文本内容
        sub_head_pos_id = offset_mapping[sub_head_id][0]
        sub_tail_pos_id = offset_mapping[sub_tail_id][1]
        sub_text = text[sub_head_pos_id:sub_tail_pos_id]


        #根据subject 获取对应的object和relation
        sub_head_seq = torch.tensor(multihot(len(mask), sub_head_id)).to(DEVICE) 
        sub_tail_seq = torch.tensor(multihot(len(mask), sub_tail_id)).to(DEVICE)

        pre_obj_head, pre_obj_tail = model.get_objs_for_specific_sub(\
            encoded_text.unsqueeze(0), sub_head_seq.unsqueeze(0), sub_tail_seq.unsqueeze(0))
        
        #  按分类找对应关系
        pre_obj_head = pre_obj_head[0].T
        pre_obj_tail = pre_obj_tail[0].T

        for j in range(len(pre_obj_head)):
            if j not in id2rel:  # 通过字典 key 检查，处理非连续和越界 ID
                continue
            obj_head_ids = torch.where(pre_obj_head[j] > OBJ_HEAD_BAR)[0]
            obj_tail_ids = torch.where(pre_obj_tail[j] > OBJ_TAIL_BAR)[0]
            for obj_head_id in obj_head_ids:
                obj_tail_ids = obj_tail_ids[obj_tail_ids >= obj_head_id]
                if len(obj_tail_ids) == 0:
                    continue
                obj_tail_id = obj_tail_ids[0]
                if mask[obj_head_id] == 0 or mask[obj_tail_id] == 0:
                    continue
                obj_head_pos_id = offset_mapping[obj_head_id][0]
                obj_tail_pos_id = offset_mapping[obj_tail_id][1]
                object_text = text[obj_head_pos_id:obj_tail_pos_id]
                triple_list.append((sub_text, id2rel[j][1], object_text))
    return list(set(triple_list))


#  评估指标
def report(model, encoded_text, pre_y, batch_text, batch_mask):

    # 计算三元结构和统计指标
    pre_sub_head, pre_sub_tail, _ , _ = pre_y
    true_triple_list = batch_text['triple_list']
    pre_triple_list = []

    correct_num  , pre_num  , true_num = 0 , 0 , 0

    # 遍历batch
    for i in range(len(pre_sub_head)):
        text = batch_text['text'][i]
        true_triple_item = true_triple_list[i]
        mask = batch_mask[i]
        offset_mapping = batch_text['offset_mapping'][i]

        sub_head_ids = torch.where(pre_sub_head[i] > SUB_HEAD_BAR)[0]
        sub_tail_ids = torch.where(pre_sub_tail[i] > SUB_TAIL_BAR)[0]

        pred_triple_item = get_triple_list(sub_head_ids, sub_tail_ids, model, \
            encoded_text[i], text, mask, offset_mapping)
        
        # 统计个数
        correct_num += len(set(true_triple_item) & set(pred_triple_item))
        pre_num += len(set(pred_triple_item))
        true_num += len(set(true_triple_item))

        pre_triple_list.append(pred_triple_item)

    precision = correct_num / (pre_num +  EPS)
    recall = correct_num / (true_num + EPS)
    f1 = 2 * precision * recall / (precision + recall + EPS)
    print('\tcorrect_num:', correct_num, 'predict_num:', pre_num, 'true_num:', true_num)
    print('\tprecision: %.3f' % precision, ' recall: %.3f' % recall, ' f1_score: %.3f' % f1)



if __name__ == '__main__':
    dataset = Dataset()
    loader = data.DataLoader(dataset,batch_size=2,shuffle=False,collate_fn=dataset.collate_fn)
    print(next(iter(loader)))
import torch.nn as nn
from transformers import BertModel
from config import *
import torch
import torch.nn.functional as F

# 忽略transformers的警告
from transformers import logging
logging.set_verbosity_error()


class CasRel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(BERT_MODEL_NAME)
        # 冻结Bert的参数，只训练下游模型
        for name,param in self.bert.named_parameters():
            param.requires_grad = False

        self.sub_head_linear = nn.Linear(BERT_DIM, 1)
        self.sub_tail_linear = nn.Linear(BERT_DIM, 1)
        self.obj_head_linear = nn.Linear(BERT_DIM, REL_SIZE)
        self.obj_tail_linear = nn.Linear(BERT_DIM, REL_SIZE)

    

    #sub的头尾标记预测 
    def get_encoded_text(self, input_ids, mask):
        return self.bert(input_ids, attention_mask=mask)[0]
    
    # 预测rel-obj矩阵
    def get_objs_for_specific_sub(self, encoded_text, sub_head_seq, sub_tail_seq):
        # 把sub_head_seq.shape变成[b, 1, c]
        sub_head_seq = sub_head_seq.unsqueeze(1).float()
        sub_tail_seq = sub_tail_seq.unsqueeze(1).float()

        # 编码文本形状 (b, c, 768)，只保留sub位置的文本信息，其他置0
        sub_head = torch.matmul(sub_head_seq, encoded_text)
        sub_tail = torch.matmul(sub_tail_seq, encoded_text)
        encoded_text = encoded_text + (sub_head + sub_tail)/2

        pre_obj_head = torch.sigmoid(self.obj_head_linear(encoded_text))
        pre_obj_tail = torch.sigmoid(self.obj_tail_linear(encoded_text))
        
        # shape [b,c,rel_size]
        return pre_obj_head, pre_obj_tail


    def get_subs(self, encoded_text):
        pre_sub_head = torch.sigmoid(self.sub_head_linear(encoded_text))
        pre_sub_tail = torch.sigmoid(self.sub_tail_linear(encoded_text))
        return pre_sub_head, pre_sub_tail

    

    def forward(self, input,mask):
        input_ids , sub_head_seq , sub_tail_seq = input
        #encoded_text的维度是[batch_size, 句子最大长度, token向量维数]
        encoded_text = self.get_encoded_text(input_ids, mask)
        # pre_sub_head和pre_sub_tail的维度是[batch_size, 句子最大长度, 1] 
        pre_sub_head, pre_sub_tail = self.get_subs(encoded_text)

        # 预测rel-obj矩阵
        pre_obj_head , pre_obj_tail = self.get_objs_for_specific_sub(
            encoded_text, sub_head_seq, sub_tail_seq)  
        
        return encoded_text, (pre_sub_head,pre_sub_tail,pre_obj_head, pre_obj_tail) 
    
    # 损失函数
    def loss_fn(self,true_y, pre_y, mask):
        def calc_loss(pre, true,mask):
            true = true.float()
            pre = pre.squeeze(-1)
            weight = torch.where(true > 0,CLS_WEIGHT_COEF[1], CLS_WEIGHT_COEF[0] )
            loss = F.binary_cross_entropy(pre, true, weight=weight, reduction='none')

            if loss.shape !=mask.shape:
                mask = mask.unsqueeze(-1)
            return torch.sum(loss * mask) / torch.sum(mask)
        
        pre_sub_head, pre_sub_tail, pre_obj_head, pre_obj_tail = pre_y
        true_sub_head, true_sub_tail, true_obj_head, true_obj_tail = true_y
        
        return calc_loss(pre_sub_head, true_sub_head, mask) * SUB_WEIGHT_COEF \
        + calc_loss(pre_sub_tail, true_sub_tail, mask) * SUB_WEIGHT_COEF \
        + calc_loss(pre_obj_head, true_obj_head, mask) \
        + calc_loss(pre_obj_tail, true_obj_tail, mask)
    

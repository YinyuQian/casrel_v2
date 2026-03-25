from utils import *
from model import *
from torch.utils import data

if __name__ == '__main__':
    model = torch.load(MODEL_DIR+f'model_9.pth', map_location=DEVICE)

    dataset = Dataset('dev')

    with torch.no_grad():

        loader = data.DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=False,collate_fn=dataset.collate_fn)
    
        correct_num  , pre_num  , true_num = 0 , 0 , 0
        pre_triple_list = []
        true_triple_list = []

        for b,(batch_mask,batch_x,batch_y) in enumerate(loader):
            
            batch_text, batch_sub_rnd = batch_x
            batch_sub, batch_obj_rel = batch_y
            
            # 整理input数据并预测
            input_mask = torch.tensor(batch_mask).to(DEVICE)
            input = (
                torch.tensor(batch_text['input_ids']).to(DEVICE),
                torch.tensor(batch_sub_rnd['head_seq']).to(DEVICE),
                torch.tensor(batch_sub_rnd['tail_seq']).to(DEVICE),  # 这里前面不能加'xxx':会变成字典形式导致报错
            )
            encode_text, pre_y = model(input, input_mask)  # 这里需要的参数从forward函数看出来

            # 整理target数据并计算损失
            true_y = (
                torch.tensor(batch_sub['head_seq']).to(DEVICE),
                torch.tensor(batch_sub['tail_seq']).to(DEVICE),
                torch.tensor(batch_obj_rel['head_mx']).to(DEVICE),
                torch.tensor(batch_obj_rel['tail_mx']).to(DEVICE),
            )
            loss = model.loss_fn(true_y, pre_y, input_mask)
            print(f'batch:{b},loss:{loss.item()}')


            # 计算三元组和统计指标
            pre_sub_head, pre_sub_tail, _ , _ = pre_y
            true_triple_item += batch_text['triple_list']


            # 遍历batch
            for i in range(len(pre_sub_head)):
                text = batch_text['text'][i]
                true_triple_item = true_triple_list[i]
                mask = batch_mask[i]
                offset_mapping = batch_text['offset_mapping'][i]

                sub_head_ids = torch.where(pre_sub_head[i] > SUB_HEAD_BAR)[0]
                sub_tail_ids = torch.where(pre_sub_tail[i] > SUB_TAIL_BAR)[0]

                pred_triple_item = get_triple_list(sub_head_ids, sub_tail_ids, model,\
                    encode_text[i], text, mask, offset_mapping)
                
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

           
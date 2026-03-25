#加载整理数据
from utils import *
from model import *
from torch.utils import data

if __name__ == '__main__':
    dataset = Dataset()
    model = CasRel().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for e in range(EPOCHS):
        loader = data.DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=True,collate_fn=dataset.collate_fn)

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

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if b % 50 == 0:
                print('Epoch: ', e, ' Batch: ', b, ' Loss: ', loss.item())
            if b % 500 == 0:
                report(model, encode_text, pre_y, batch_text, batch_mask)        
        
        if e%3==0:
            torch.save(model,MODEL_DIR+f'model_{e}.pth')
        

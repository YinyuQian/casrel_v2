# 基于rag的关系抽取

# 数据集
采用CMeIE数据集
词库采用THUOCL作为专有名词库

#  模型参数分析
1、输入句子中每个token的id，输出词向量，输出subject
2、只随机取一个sub预测对应rel的object的矩阵
batch_mask,(batch_text,batch_sub_rnd),(batch_sub,butch_obj_rel)  文本id，随机取的一个sub

# part
1、config配置路径信息
2、process.py 处理数据集，为schema中的关系生成编号，保存到output中的rel.csv
3、utils.py 封装数据集的处理函数(工具函数)。
定义pytorch中dataset虚函数的类getitem()和len() 
json解析三元组id信息  //输入模型运算的应该是一个序列
dataloader加载数据
4、模型处理
预测实体：头和尾的位置序列
预测方法：通过一层全连接层预测

预测关系和客体矩阵：
具体方法：根据参数中sub位置，找到对应词向量，加到句子每个词上，再连一个全连接层
例：[3,2,4]代表每个batch三句话，每句话俩个字，每个字编码成4维向量
模型中的实体开始的字处的向量加到句子的每个向量处

# 实验配置
向量数据库：faiss


# problem
只能取就近预测的实体，长的嵌套实体无法预测

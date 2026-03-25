import json
import pandas as pd
from config import *

'''
# 从给定的模式文件（SCHEMA_PATH）中提取关系类别，并将其保存为一个CSV文件（REL_PATH）(文件名为rel.csv)
def generate_rel():
    with open(SCHEMA_PATH, 'r', encoding='utf-8') as f:  
        rel_list = []
        for line in f.readlines(): 
            info = json.loads(line)
            rel_list.append(info['predicate'])  
        rel_dict = {v: k for k, v in enumerate(rel_list)}   
        df = pd.DataFrame(rel_dict.items())         
        df.to_csv(REL_PATH, header=None, index=None)
'''

# 从数据文件中提取类型-关系-类型三元组，并保存为CSV文件
def generate_rel():
    with open(SCHEMA_PATH, 'r', encoding='utf-8') as f:  
        rel_list = []
        for line in f.readlines(): 
            info = json.loads(line)
            rel_list.append((info['subject_type'], info['predicate'], info['object_type']))  
        rel_dict = {v: k for k, v in enumerate(rel_list)}   
        df = pd.DataFrame(rel_dict.items())        
        df.to_csv(REL_PATH, header=None, index=None)

if __name__ == '__main__':
    generate_rel()
   

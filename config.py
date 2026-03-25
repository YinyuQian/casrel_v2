import torch

REL_PATH = './data/output/rel.csv'
REL_SIZE = 53     #schema中的关系数
SCHEMA_PATH = './data/input/53_schemas.json'

TRAIN_PATH = './data/input/CMeIE_train.json'
TEST_PATH = './data/input/CMeIE_test.json'
DEV_PATH = './data/input/CMeIE_dev.json'

BERT_MODEL_NAME = './huggingface1/bert-base-chinese/'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BATCH_SIZE = 100
EPOCHS = 50
LR = 5e-5
BERT_DIM = 768
MODEL_DIR = './data/output/'

# 权重参数配置：0的数量远多于1的数量，因此将0的权重系数设为0.3，1的权重系数设为1
# 模型先匹配subject，再匹配object，对sub误差也做适当加权
CLS_WEIGHT_COEF = [0.3, 1.0]
SUB_WEIGHT_COEF = 3
EPS = 1e-10

SUB_HEAD_BAR = 0.5
SUB_TAIL_BAR = 0.5

OBJ_HEAD_BAR = 0.5
OBJ_TAIL_BAR = 0.5

#  embedding相关配置
BERT_MODEL_DIR = './huggingface1/bert-base-chinese'
DATA_FILE = './data/rag_data/medical.txt'
INDEX_PATH = './data/output/medical_faiss.index'
DOC_PATH = './data/output/medical_docs.npy'
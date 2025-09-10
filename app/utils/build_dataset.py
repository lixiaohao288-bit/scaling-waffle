from tqdm import tqdm
import time
from datetime import timedelta

from app.utils.build_iterator import DatasetIterator

#构建词汇表（Vocabulary)
CLS = "[CLS]"

def build_dataset(config):
    """
    根据配置信息构建模型训练所需的数据集
    :param config: (object)配置信息对象，包含有关数据集和模型的相关参数
    :return: train, test, dev，包含三个元组
    """
    # 1、使用load_dataset函数加载训练集、测试集、验证集
    train = load_dataset(config, config.train_path, config.pad_size)
    test = load_dataset(config, config.test_path, config.pad_size)
    dev = load_dataset(config, config.dev_path, config.pad_size)
    # 2、返回三个元组，分别是训练集、测试集、验证集
    return train, test, dev


def load_dataset(config, path, pad_size=32):
    """
    加载并处理单个数据集文件
    :param config: 配置文件对象
    :param path: 数据集文件路径
    :param pad_size: 填充到的序列长度，默认为32
    :return: contents，包含处理后的数据列表
    """
    # 1、用于存储处理后的数据列表
    contents = []
    # 2、打开数据集文件
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        # 遍历文件内容
        for line in tqdm(f):
            lin = line.strip()
            if not lin:
                continue
            #分隔每行内容和标签
            content, label = lin.split("\t")
            #使用分词器对内容进行分词
            token = config.tokenizer.tokenize(content)
            #在分词位置前加入[CLS]标记
            token = [CLS] + token
            #计算序列长度
            seq_len = len(token)
            #定义变量用于存储填充掩码
            mask=[]
            #将分词结果转换为词汇索引
            token_ids = config.tokenizer.convert_tokens_to_ids(token)
            #对序列长度进行判断
            if pad_size:
                #如果序列长度小于设定长度
                if len(token_ids) < pad_size:
                    mask = [1] * len(token_ids) + [0] * (pad_size - len(token))
                    token_ids += [0] * (pad_size - len(token))
                else:
                    mask = [1] * pad_size
                    token_ids = token_ids[:pad_size]
                    seq_len = pad_size
            contents.append((token_ids, int(label), seq_len, mask))
    return contents

def build_iterator(dataset, config):
    iter = DatasetIterator(dataset, config.batch_size, config.device, config.model_name)
    return iter

def get_time_dif(start_time):
    end_time = time.time()
    time_dif = end_time - start_time
    return timedelta(seconds=int(round(time_dif)))
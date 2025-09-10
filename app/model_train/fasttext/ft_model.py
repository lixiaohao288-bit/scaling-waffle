import os
import time

import jieba
from flask import current_app
import fasttext

class FastTextModel:
    '''fasttext模型类'''
    def __init__(self):
        self.class_txt_path = os.path.join(current_app.root_path,"data","class.txt")
        self.train_txt_path = os.path.join(current_app.root_path, "data", "train.txt")
        self.test_txt_path = os.path.join(current_app.root_path, "data", "test.txt")
        self.dev_txt_path = os.path.join(current_app.root_path, "data", "dev.txt")
        self.train_fast_path = os.path.join(current_app.root_path, "data", "train_fast.txt")
        self.test_fast_path = os.path.join(current_app.root_path, "data", "test_fast.txt")
        self.dev_fast_path = os.path.join(current_app.root_path, "data", "dev_fast.txt")
        self.stop_words_path = os.path.join(current_app.root_path, "data", "stopwords.txt")
        self.model_fast_path = os.path.join(current_app.root_path, "models/fast")

    def get_id_label(self):
        '''获取分类字典'''
        #存储数据集中的类别信息
        id_to_label = {}
        idx = 0
        with open(self.class_txt_path,"r",encoding="utf-8") as f:
            for line in f.readlines():
                line = line.strip("\n").strip()
                id_to_label[idx] = line
                idx += 1
        return id_to_label

    def train_data_save(self):
        train_data = []
        with open(self.train_txt_path,"r",encoding="utf-8") as f:
            next(f)
            for line in f.readlines():
                line = line.strip("\n").strip()
                #获取文本和对应的标签信息
                sentence, label = line.split("\t")
                #获取标签id和名称
                label_id = int(label)
                label_name = self.get_id_label()[label_id]
                #构建fasttext需要的训练集数据
                new_label = '__label__' + label_name
                #处理文本，按字或按词划分
                sent_char = ' '.join(list(sentence))
                #将文本和标签组合为fasttext规定格式
                new_sentence = new_label + ' ' + sent_char
                train_data.append(new_sentence)
        print(train_data[:5])

        with open(self.train_fast_path,"w",encoding="utf-8") as file:
            for data in train_data:
                file.write(data + "\n")
        print("训练完毕")

    def test_data_save(self):
        test_data = []
        with open(self.test_txt_path,"r",encoding="utf-8") as f:
            next(f)
            for line in f.readlines():
                line = line.strip("\n").strip()
                #获取文本和对应的标签信息
                sentence, label = line.split("\t")
                #获取标签id和名称
                label_id = int(label)
                label_name = self.get_id_label()[label_id]
                #构建fasttext需要的训练集数据
                new_label = '__label__' + label_name
                #处理文本，按字或按词划分
                sent_char = ' '.join(list(sentence))
                #将文本和标签组合为fasttext规定格式
                new_sentence = new_label + ' ' + sent_char
                test_data.append(new_sentence)
        print(test_data[:5])

        with open(self.test_fast_path,"w",encoding="utf-8") as file:
            for data in test_data:
                file.write(data + "\n")
        print("训练完毕")

    def dev_data_save(self):
        dev_data = []
        with open(self.dev_txt_path,"r",encoding="utf-8") as f:
            next(f)
            for line in f.readlines():
                line = line.strip("\n").strip()
                #获取文本和对应的标签信息
                sentence, label = line.split("\t")
                #获取标签id和名称
                label_id = int(label)
                label_name = self.get_id_label()[label_id]
                #构建fasttext需要的训练集数据
                new_label = '__label__' + label_name
                #处理文本，按字或按词划分
                sent_char = ' '.join(list(sentence))
                #将文本和标签组合为fasttext规定格式
                new_sentence = new_label + ' ' + sent_char
                dev_data.append(new_sentence)
        print(dev_data[:5])

        with open(self.dev_fast_path,"w",encoding="utf-8") as file:
            for data in dev_data:
                file.write(data + "\n")
        print("训练完毕")

    def fast_model_train(self):
        model = fasttext.train_supervised(self.train_fast_path, wordNgrams = 2)
        print(f"词的数量{len(model.words)}")
        print(f"标签值{len(model.labels)}")

        #开启模型测试
        result = model.test(self.test_fast_path)
        return result

    def fast_model_optimization(self):
        '''fasttext模型优化'''
        model = fasttext.train_supervised(self.train_fast_path,
                                  autotuneValidationFile = self.dev_fast_path,
                                  autotuneDuration = 6,
                                  wordNgrams = 2,
                                  verbose = 3)
        result = model.test(self.test_fast_path)
        #获取时间，作为模型文件名称
        time1 = int(time.time())
        #拼接模型存放路径
        model_save_path = f"{self.model_fast_path}/toutiao_fasttext_{time1}.bin"
        #模型保存
        model.save_model(model_save_path)

    def model_predict(self, text):
        '''fasttext模型预测'''
        print("FastText 收到原文：", repr(text))
        # print("FastText 分词后：", repr(input_text))
        #加载自定义停用词表
        jieba.load_userdict(self.stop_words_path)
        #提供训练好的模型路径
        model_save_path = f"{self.model_fast_path}/toutiao_fasttext_1756198408.bin"
        #实例化fasttext对象，加载模型参数用于推断,提供服务请求
        model = fasttext.load_model(model_save_path)
        print("FastText模型实例化完毕")
        #对请求文本进行处理,前面加在是基于分词的模型，所以这里需要对text进行分词操作
        input_text = " ".join(jieba.lcut(text))
        #模型预测
        res = model.predict(input_text)
        prediction_name = res[0][0]
        return prediction_name
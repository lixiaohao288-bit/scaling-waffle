import torch
import os
from flask import current_app
from transformers import BertTokenizer, BertConfig

class Config(object):
    def __init__(self):
        self.model_name = 'bert_model'
        self.data_path = os.path.join(current_app.root_path, "data")
        self.train_path = f"{self.data_path}\\train.txt"
        self.test_path = f"{self.data_path}\\test.txt"
        self.dev_path = f"{self.data_path}\\dev.txt"
        self.class_list = [x.strip() for x in open(f"{self.data_path}\\class.txt").readlines()]
        self.save_path = os.path.join(current_app.root_path, "models\\bert")
        if not os.path.exists(self.save_path):
            os.mkdir(self.save_path)
        self.model_save_path = f"{self.save_path}\\{self.model_name}.pt"
        self.model_quantized_save_path = f"{self.save_path}\\{self.model_name}_quantized.pt"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = len(self.class_list)
        self.num_epochs = 2
        self.batch_size = 128
        self.pad_size = 32
        self.learning_rate = 5e-5
        self.bert_path = os.path.join(current_app.root_path, "bert_pretrain")
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.bert_config = BertConfig.from_pretrained(f"{self.bert_path}\\bert_config.json")
        self.hidden_size = 768
        self.CLS = '[CLS]'
        self.SEP = '[SEP]'
        self.id_to_name = {i: cls for i, cls in enumerate(self.class_list)}

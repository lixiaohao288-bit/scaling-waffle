import torch.nn as nn
import time
from tqdm import tqdm
from sklearn import metrics
from torch.optim import AdamW
import torch
from ...utils.build_dataset import get_time_dif, build_iterator, build_dataset
import numpy as np
import torch.nn.functional as F
from .config import Config
from .bert_model import MyBertModel


class BertModelTrainer:
    def loss_fn(self, outputs, labels):
        """
        定义损失函数 使用交叉熵损失
        :param outputs: 输出
        :param labels: 标签
        :return: 损失对象
        """
        return nn.CrossEntropyLoss()(outputs, labels)

    def train(self, config, model, train_iter, dev_iter):
        """
        模型训练函数
        :param config: 配置信息对象
        :param model: 待训练的模型
        :param train_iter: 训练集迭代器
        :param dev_iter: 验证集迭代器
        :return: None
        """
        # 记录开始训练的时间
        start_time = time.time()
        # 参数优化器设置
        param_optimizer = list(model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {"params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
             "weight_decay": 0.01
             },
            {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0
             }]
        # 设置优化器
        optimizer = AdamW(optimizer_grouped_parameters, lr=config.learning_rate)
        dev_best_loss = float('inf')
        # 将模型设置为训练模型
        model.train()
        # 遍历每个轮次
        for epoch in range(config.num_epochs):
            total_batch = 0
            print(f"Epoch--[{epoch + 1}/{config.num_epochs}]")
            # 遍历每个批次
            for i, (trains, labels) in enumerate(tqdm(train_iter)):
                # 模型前向传播
                outputs = model(trains)
                # 梯度清零
                model.zero_grad()
                # 计算损失
                loss = self.loss_fn(outputs, labels)
                # 反向传播
                loss.backward()
                # 参数更新
                optimizer.step()
                # 每100个batch输出在训练集和验证集上的效果
                if total_batch % 100 == 0 and total_batch != 0:
                    true = labels.data.cpu()
                    predict = torch.max(outputs.data, 1)[1].cpu()
                    train_acc = metrics.accuracy_score(true, predict)
                    # 评估验证集效果
                    dev_acc, dev_loss = self.evaluate(config, model, dev_iter)
                    # 如果验证集损失更低 保存模型参数
                    if dev_loss < dev_best_loss:
                        dev_best_loss = dev_loss
                        torch.save(model.state_dict(), config.model_save_path)
                        improve = "*"
                    else:
                        improve = ""
                    # 计算时间差
                    time_dif = get_time_dif(start_time)
                    # 输出训练和验证集上的效果
                    msg = ("Iter: {0:>6}, Train Loss: {1:>5.2}, Train Acc: {2:>6.2%},"
                           "Val Loss: {3:>5.2}, Val Acc: {4:>6.2%}")
                    print(msg.format(total_batch, loss.item(), train_acc, dev_loss, dev_acc, time_dif, improve))
                    # 评估完成后将模型置于训练模式 更新参数
                    model.train()
                # 将每个batch结束后累加
                total_batch += 1

    def evaluate(self, config, model, data_iter, test=False):
        """
        模型评估函数。
        参数：
        - config: 配置信息对象。
        - model: 待评估的模型。
        - data_iter: 数据迭代器。
        - test: 是否为测试集评估。
        """

        # 采用量化模型进行推理时需要关闭
        model.eval()
        loss_total = 0
        # 预测结果
        predict_all = np.array([], dtype=int)
        # label信息
        labels_all = np.array([], dtype=int)
        # 不进行梯度计算
        with torch.no_grad():
            # 遍历数据集
            for texts, labels in data_iter:
                # 将数据送入网络中
                outputs = model(texts)
                # 损失函数
                loss = F.cross_entropy(outputs, labels)
                # 损失和
                loss_total += loss
                # 获取label信息
                labels = labels.data.cpu().numpy()
                # 获取预测结果
                predic = torch.max(outputs.data, 1)[1].cpu().numpy()
                labels_all = np.append(labels_all, labels)
                predict_all = np.append(predict_all, predic)
        # 计算准确率
        acc = metrics.accuracy_score(labels_all, predict_all)

        if test:
            # 如果是测试集评估，计算分类报告和混淆矩阵
            report = metrics.classification_report(labels_all, predict_all, target_names=config.class_list, digits=4)
            confusion = metrics.confusion_matrix(labels_all, predict_all)
            return acc, loss_total / len(data_iter), report, confusion
        else:
            # 如果是验证集评估，仅返回准确率和平均损失
            return acc, loss_total / len(data_iter)

    def test(self, config, model, test_iter):
        """
        模型测试，用于在测试集上进行最终的模型测试
        :param config: 配置信息对象
        :param model: 待测试的模型
        :param test_iter: 测试集的数据迭代器
        :return:
        """
        # 定义开始时间
        start_time = time.time()
        # 调用验证方法计算评估指标
        test_acc, test_loss, test_report, test_confusion = self.evaluate(config, model, test_iter, test=True)
        # 打印测试结果信息，输出测试集上的损失、准确率、分类评估和混淆矩阵等信息
        print(f"Test Loss: {test_loss:.2f}, Test Acc: {test_acc:.2f}")
        print("Precision Recall and F1 Score...")
        print(test_report)
        print("Confusion Matrix...")
        print(test_confusion)
        time_dif = get_time_dif(start_time)
        print("Time elapsed: ", time_dif)

    def inference(self, config, model, input_text, pad_size=32):
        """
        模型推理方法，用于对输入文本进行分析的推理
        :param config:
        :param model:
        :param input_text:
        :param pad_size:
        :return:
        """
        # 1、加载BERT模型
        model.load_state_dict(torch.load(config.model_save_path, map_location=config.device),strict=False)
        # 2、对输入文本进行分词和预处理
        content = config.tokenizer.tokenize(input_text)
        content = [config.CLS] + content
        seq_len = len(content)
        # 3、文本在词表中对应编码索引
        token_ids = config.tokenizer.convert_tokens_to_ids(content)
        # 4、填充或截断文本至指定长度
        if seq_len < pad_size:
            mask = [1] * len(token_ids) + [0] * (pad_size - seq_len)
            token_ids += ([0] * (pad_size - seq_len))
        else:
            mask = [1] * pad_size
            token_ids = token_ids[:pad_size]
            seq_len = pad_size
        # 5、将处理后的文本转换为Pytorch Tensor
        x = torch.LongTensor(token_ids).to(config.device)
        seq_len = torch.LongTensor(seq_len).to(config.device)
        mask = torch.LongTensor(mask).to(config.device)
        # 增加一维，表示batch_size为1
        x = x.unsqueeze(0)
        seq_len = seq_len.unsqueeze(0)
        mask = mask.unsqueeze(0)
        data = (x, seq_len, mask)
        # 7、模型推理
        output = model(data)
        # 8、获取模型预测的结果
        predict_result = torch.max(output.data, 1)[1]
        return predict_result

    # def quantification(self, model, config, test_iter):
    #     """
    #     模型量化
    #     :param model:
    #     :param config:
    #     :param test_iter:
    #     :return:
    #     """
    #     # 1、加载模型
    #     model.load_state_dict(torch.load(config.model_save_path, map_location="cpu",strict=False))
    #     # 2、量化BERT模型
    #     quantized_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    #     print(quantized_model)
    #     # 3.测试量化后的模型在测试集上的表现
    #     self.test(config, quantized_model, test_iter)
    #     # 4.保存量化后的模型
    #     torch.save(quantized_model, config.model_quantized_save_path)

    def quantification(self, model, config, test_iter):
        """模型量化"""
        try:
            # 1、确保模型在CPU上（量化仅支持CPU）
            model = model.to("cpu")
            print("Model moved to CPU for quantization.")

            # 2、加载训练好的权重（处理版本兼容和安全警告）
            state_dict = torch.load(
                config.model_save_path,
                map_location="cpu",
                weights_only=True  # 解决安全警告
            )
            # 加载权重，忽略不匹配的参数（如position_ids）
            model.load_state_dict(state_dict, strict=False)
            print(f"Successfully loaded weights from {config.model_save_path}")

            # 3、动态量化模型（仅量化Linear层，平衡精度和速度）
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear},  # 目标量化层：全连接层（BERT的核心计算层）
                dtype=torch.qint8  # 量化精度：8位整数（减少显存占用）
            )
            print("Quantized model structure:\n", quantized_model)

            # 4、测试量化后的模型性能（准确率、速度）
            print("Testing quantized model on test set...")
            self.test(config, quantized_model, test_iter)

            # 5、保存量化模型
            torch.save(quantized_model, config.model_quantized_save_path)
            print(f"Quantized model saved to {config.model_quantized_save_path}")

        except FileNotFoundError:
            raise Exception(f"Weight file not found at {config.model_save_path}! Please run 'train' first.")
        except Exception as e:
            raise Exception(f"Quantization failed: {str(e)}")

    # def model_application(self, identifier, input_text=""):
    #     """
    #     应用模型进行训练测试
    #     :param identifier: 标识符   train 进行模型训练   test 模型测试
    #     :return:
    #     """
    #     # 1、设置随机种子 保证实验可重复性
    #     np.random.seed(1)
    #     torch.manual_seed(1)
    #     torch.cuda.manual_seed_all(1)
    #     torch.backends.cudnn.deterministic = True  # 保证每次结果一样
    #     print("Loading data for Bert Model...")
    #     # 2、实例化配置信息对象
    #     config = Config()
    #     # 3、构建训练集 验证集 测试集和数据迭代器
    #     train_data, dev_data, test_data = build_dataset(config)
    #     # 4、构建数据迭代器对象
    #     train_iter = build_iterator(train_data, config)
    #     dev_iter = build_iterator(dev_data, config)
    #     test_iter = build_iterator(test_data, config)
    #     # for i in test_iter:
    #     #     print(i)
    #     # 5、创建模型实例 并移至指定设备
    #     model = MyBertModel(config).to(config.device)
    #     # 6、条件判断identifier值
    #     if identifier == "train":
    #         # 模型训练
    #         self.train(config, model, train_iter, dev_iter)
    #     elif identifier == "test":
    #         # 模型测试
    #         self.test(config, model, test_iter)
    #     elif identifier == "inference":
    #         # 模型推理
    #         predict_result = self.inference(config, model, input_text)
    #         # 获取类别名
    #         result = config.id_to_name[predict_result.item()]
    #         return result
    #     elif identifier == "quantification":
    #         # 模型量化
    #         self.quantification(model, config, test_iter)

    def model_application(self, identifier, input_text=""):
        # 1、设置随机种子 保证实验可重复性
        np.random.seed(1)
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)
        torch.backends.cudnn.deterministic = True
        print("Loading data for Bert Model...")
        # 2、实例化配置信息对象
        config = Config()
        # 3、构建数据迭代器（复用原有逻辑）
        train_data, dev_data, test_data = build_dataset(config)
        train_iter = build_iterator(train_data, config)
        dev_iter = build_iterator(dev_data, config)
        test_iter = build_iterator(test_data, config)
        # 4、创建模型实例（仅创建1次，后续复用）
        model = MyBertModel(config).to(config.device)

        # 新增：根据identifier加载权重（test/quantification需要）
        if identifier in ["test", "quantification"]:
            # 加载训练保存的权重（确保train已执行过，权重文件存在）
            try:
                # 修正后代码（添加strict=False）
                model.load_state_dict(
                    torch.load(config.model_save_path, map_location=config.device),
                    strict=False  # 忽略权重文件中与当前模型不匹配的参数
                )
                print(f"Successfully loaded model weights from {config.model_save_path}")
            except FileNotFoundError:
                raise Exception("Model weights not found! Please run 'train' first.")

        # 5、执行具体逻辑（训练/测试/量化）
        if identifier == "train":
            self.train(config, model, train_iter, dev_iter)
        elif identifier == "test":
            self.test(config, model, test_iter)
        elif identifier == "inference":
            predict_result = self.inference(config, model, input_text)
            result = config.id_to_name[predict_result.item()]
            return result
        elif identifier == "quantification":
            self.quantification(model, config, test_iter)
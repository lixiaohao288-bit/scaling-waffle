import os
import jieba
import numpy as np
import pandas as pd
from icecream import ic
from collections import Counter
from flask import current_app
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
import joblib  # 用于保存/加载模型和TF-IDF向量器
import os  # 用于创建模型保存目录
from tqdm import tqdm

class RandomForestAnalysis:
    def __init__(self):
        self.train_path = os.path.join(current_app.root_path, "data", "train.txt")
        self.train_csv_path = os.path.join(current_app.root_path, "data", "train_new.csv")
        self.stopwords_path = os.path.join(current_app.root_path, "data", "stopwords.txt")
        self.class_path = os.path.join(current_app.root_path, "data", "class.txt")
        # 新增：模型和TF-IDF向量器保存路径（确保目录存在）
        self.model_save_dir = os.path.join(current_app.root_path, "model_saved", "random_forest")
        self.model_fast_path = os.path.join(current_app.root_path, 'models/fast')
        os.makedirs(self.model_save_dir, exist_ok=True)  # 自动创建目录（不存在时）
        self.model_forest_path = os.path.join(self.model_save_dir, "rf_model.pkl")
        self.tfidf_forest_path = os.path.join(self.model_save_dir, "tfidf_vectorizer.pkl")

    def analyze_data(self):
        """获取数据的主函数"""
        try:
            # 读取csv文件
            content = pd.read_csv(self.train_path, sep="\t")
            # 为数据添加列名
            content.columns = ["sentence", "label"]
            # 打印前10行
            print(content.head(10))
            # 获取样本数量
            print(len(content))
            # 统计每个类别的数量
            count = Counter(content.label.values)
            # 打印信息
            print(count)
            print(len(count))
            print("=" * 50)
            return count, content
        except FileNotFoundError:
            return {"error": f"未找到数据文件：｛self.train_path｝"}
        except Exception as e:
            return {"error": f"分析数据时出错：{str(e)}"}

    def data_statistics(self):
        """分析样本主函数"""
        count, content = self.analyze_data()
        # 统计样本总量
        total = 0
        # 遍历每个类别的样本总数
        for i, v in count.items():
            total += v
        print(total)
        # 计算每个类别样本数量的比例
        for i, v in content.items():
            print(i, v / total * 100, '%')
        print("=" * 50)
        # 统计每行样本的长度
        content['sentence_len'] = content['sentence'].apply(len)
        print(content.head(10))
        length_mean = np.mean(content['sentence_len'])
        length_std = np.std(content['sentence_len'])
        print('length_mean = ', length_mean)
        print('length_std = ', length_std)

    # 结巴分词
    def cut_sentence(self):
        """"
        数据处理主西数
        """
        count, content = self.analyze_data()
        content["words"] = content["sentence"].apply(lambda s: list(jieba.cut(s)))
        print(content.head(10))
        content["words"] = content["sentence"].apply(lambda s: " ".join(list(jieba.cut(s))))
        # 将分词后的结果保留30个
        content["words"] = content["words"].apply(lambda s: ' '.join(s.split())[:30])
        print(content.head(10))
        # 将結果存放到CSV文件中
        content.to_csv(self.train_csv_path)

    def train_model(self):
        try:
            # 1. 读取预处理后的CSV数据
            print("1. 读取预处理数据...")
            content = pd.read_csv(self.train_csv_path)
            stop_words = open(self.stopwords_path, encoding="utf-8").read().split()

            # 2. 构建TF-IDF向量器并拟合数据
            print("2. 构建TF-IDF向量器...")
            tfidf = TfidfVectorizer(stop_words=stop_words)
            corpus = content["words"].values
            # 添加进度条显示TF-IDF拟合过程
            with tqdm(total=len(corpus), desc="TF-IDF拟合") as pbar:
                # 分批处理来显示进度（实际是一次性处理，这里仅为展示进度）
                text_vectors = tfidf.fit_transform(corpus)
                pbar.update(len(corpus))

            # 3. 准备标签
            target = content["label"]

            # 4. 划分训练集/测试集
            print("3. 划分训练集和测试集...")
            x_train, x_test, y_train, y_test = train_test_split(
                text_vectors, target, test_size=0.2, random_state=42
            )

            # 5. 训练随机森林模型
            print("4. 训练随机森林模型...")

            # 自定义进度条回调函数
            class ProgressBarCallback:
                def __init__(self, total):
                    self.pbar = tqdm(total=total, desc="模型训练")

                def __call__(self, i, **kwargs):
                    self.pbar.update(1)

                def close(self):
                    self.pbar.close()

            # 初始化进度条（n_estimators为树的数量，作为总进度）
            progress_callback = ProgressBarCallback(total=100)  # 对应n_estimators=100
            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                verbose=0,  # 关闭默认输出
                warm_start=True  # 允许增量训练
            )

            # 逐个训练树并更新进度条
            for i in range(100):
                model.n_estimators = i + 1
                model.fit(x_train, y_train)
                progress_callback(i)
            progress_callback.close()

            # 6. 评估模型
            print("5. 评估模型性能...")
            y_pred = model.predict(x_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average="weighted")
            recall = recall_score(y_test, y_pred, average="weighted")
            f1 = f1_score(y_test, y_pred, average="weighted")

            ic(f"准确率: {accuracy:.4f}, 精确率: {precision:.4f}, 召回率: {recall:.4f}, F1: {f1:.4f}")

            # 7. 保存模型和TF-IDF向量器
            print("6. 保存模型和向量器...")
            joblib.dump(model, self.model_forest_path)
            joblib.dump(tfidf, self.tfidf_forest_path)
            ic(f"模型保存至: {self.model_forest_path}")
            ic(f"TF-IDF向量器保存至: {self.tfidf_forest_path}")

            return accuracy
        except FileNotFoundError as e:
            ic(f"文件缺失: {str(e)}")
            return {"error": f"文件缺失: {str(e)}"}
        except Exception as e:
            ic(f"训练失败: {str(e)}")
            return {"error": f"训练失败: {str(e)}"}

    def inference(self, input_text):
        """
        随机森林模型推理：输入文本 → 分类结果
        :param input_text: 待分类的短文本（str）
        :return: 分类标签（str）或错误信息（dict）
        """
        try:
            # 1. 检查模型和TF-IDF向量器是否存在（需先运行train_model训练）
            if not os.path.exists(self.model_forest_path) or not os.path.exists(self.tfidf_forest_path):
                return {"error": "随机森林模型未训练，请先运行train_model方法"}

            # 2. 加载已保存的模型和向量器
            model = joblib.load(self.model_forest_path)
            tfidf = joblib.load(self.tfidf_forest_path)
            stop_words = open(self.stopwords_path, encoding="utf-8").read().split()

            # 3. 文本预处理（与训练数据保持完全一致！）
            # 3.1 结巴分词 → 用空格连接
            cut_text = " ".join(list(jieba.cut(input_text)))
            # 3.2 截取前30个字符（与train_model中cut_sentence逻辑一致）
            processed_text = ' '.join(cut_text.split())[:30]
            # 3.3 转为列表（TF-IDF需要批量输入格式）
            text_input = [processed_text]

            # 4. 用训练好的TF-IDF向量器转换文本（注意：用transform，不是fit_transform！）
            text_vector = tfidf.transform(text_input)

            # 5. 模型预测
            pred_label = model.predict(text_vector)[0]  # 取第一个结果（单文本输入）

            # 6. （可选）获取预测置信度（概率）
            pred_prob = model.predict_proba(text_vector)[0].max()  # 最大概率值
            with open(self.class_path,'r',encoding="utf-8") as f:
                predict = f.readlines()[pred_label].strip("\n")
            return str(predict)

        except Exception as e:
            return {"error": f"推理失败: {str(e)}"}

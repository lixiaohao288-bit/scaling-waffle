from transformers import BertModel

from app import create_app
from app.model_train.fasttext.ft_model import FastTextModel
from flask import render_template, request, jsonify
from app.model_train.bert.model_train_predict import BertModelTrainer
from app.model_train.random_forest.rf_model import RandomForestAnalysis

app = create_app()


@app.route('/')
def hello_world():
    return render_template("index.html")


@app.route('/v1/main_server', methods=['POST'])
def predict_text():
    """预测文本分类"""
    try:
        # 获取请求数据
        data = request.get_json()
        text = data.get('text', '').strip()

        if not text:
            return jsonify({
                'success': False,
                'error': '文本内容不能为空'
            }), 400

        # 创建模型实例并进行预测
        fast_model = FastTextModel()
        results = fast_model.predict(text, k=3)

        # 格式化结果
        result_text = f"预测结果:\n"
        for i, result in enumerate(results, 3):
            result_text += f"{i}. {result['label']} (置信度: {result['probability']:.4f})\n"

        return jsonify({
            'success': True,
            'result': result_text.strip(),
            'details': results
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'预测失败: {str(e)}'
        }), 500


@app.route("/bert_model")
def bert_model():
    # 1. 实例化对象
    bert_model_trainer = BertModelTrainer()
    # 2. 模型训练
    # bert_model_trainer.model_application("train")
    # 3.模型测试
    # bert_model_trainer.model_application("test")
    # 4、模型量化
    # bert_model_trainer.model_application("quantification")

    return "OK"

    # # @app.route('/ft_model')
    # # def ft_model():
    # fast_model = FastTextModel()
    # fast_model.train_data_save()
    # fast_model.test_data_save()
    # fast_model.dev_data_save()
    # fast_model.fast_model_train()
    # fast_model.fast_model_optimization()
    # return "模型训练完成！"


# @app.route("/bert_inference", methods=['POST'])
# def bert_inference():
#     data = request.get_json()
#     text = data.get('text', '').strip()
#     if not text:
#         return jsonify({"success": False, "error": "文本不能为空"}), 400
#
#     bert_model = BertModelTrainer()
#     result = bert_model.model_application("inference", input_text=text)
#     return jsonify({"success": True, "result": f"BERT模型推理：{result}"})

@app.route("/fast_bert_inference", methods=['POST'])
def fast_bert_inference():
    data = request.get_json(force=True)
    text = data.get('text', '').strip()

    fast_model = FastTextModel()
    bert_model = BertModelTrainer()
    rf_model = RandomForestAnalysis()
    result_bert = bert_model.model_application("inference", input_text=text)
    result_fast = fast_model.model_predict(data["text"])
    result_rf = rf_model.inference(text)
    return jsonify({"success": True,
                    "result_bert": f"BERT模型推理：{result_bert}",
                    "result_fast": f"FAST模型推理：{result_fast}",
                    "result_rf": f"随机森林模型推理：{result_rf}"})


@app.route("/rf_train")
def rf_train():
    rf = RandomForestAnalysis()
    result = rf.train_model()
    # if result is None:
    #     return "随机森林模型训练失败，请查看控制台日志"
    # if isinstance(result, dict) and "error" in result:
    #     return result["error"]
    # return f"随机森林模型训练完成，准确率：{result:.4f}"


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=4090, debug=False)

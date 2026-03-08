#使用Ragas快速评估
#安装ragas依赖
from langchain_community.embeddings import DashScopeEmbeddings
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_correctness,context_recall,context_precision
from config.load_key import load_key
from utils.model import llm


data_samples = {
    #测试问题
    'question':[
        'SeaDroneSee Object v2的测试集有多少张？',
        'SeaDroneSee Object v2的测试集有多少张？',
        'SeaDroneSee Object v2的测试集有多少张？'
     ],
    #RAG应用给出的答案
    'answer': [
        'SeaDroneSee Object v2的测试集有3,750张图像。',
        'SeaDroneSee Object v2的测试集有3,750张图像。',
        'SeaDroneSee Object v2的测试集有3,750张图像。'
    ],
    #正确的答案
    'ground_truth':[
        'SeaDroneSee Object v2的测试集有3,750张图像',
        'SeaDroneSee Object v2的测试集有3,750张图像。',
        'SeaDroneSee Object v2的测试集有3,750张图像。' 
    ],
     'contexts': [
        """ 
        --- 片段 1 ---
        4.3 数据集
        SeaDroneSee Object v2 [33]是一个海上目标检测数据集，包含 14,227 幅图像
        降8,930 幅用于训练，1,547 幅用于验证，3,750 幅用于测试），主要用于搜索和
        救援任务。

        --- 片段 2 ---
        实验结果表明，
        YOLO-Lite+在 SeaDroneSee Object V2数据集上的 mAP@0.5 和 mAP@0.5:0.95 分
        别达到 73.9%和 40.

        --- 片段 3 ---
        Finally, a SimAM parameter-free
        attention mechanism is incorporated to further enhance feature extrac tion without
        additional computational burden.Experimental results show that YOLO-Lite+ achieves
        73.9% mAP@0.5 and 40.7% mAP@0.5:0.95 on the SeaDroneSee Object V2 dataset,
        representing improvements of 17.9% and 9.1%, respectively, over the baseline model
        YOLOv8n.

        --- 片段 4 ---
        2%和 40.3%，计算复杂度降 11.8
        GFLOPs， 推理速度提升 80.6 FPS， 体现良好轻量化特性。 结合SPDConv、C2f-
        Finally, a SimAM parameter-free
        attention mechanism is incorporated to further enhance feature extrac tion without
        additional computational burden.Experimental results show that YOLO-Lite+ achieves
        73.9% mAP@0.5 and 40.7% mAP@0.5:0.95 on the SeaDroneSee Object V2 dataset,
        representing improvements of 17.9% and 9.1%, respectively, over the baseline model
        YOLOv8n.'"""
    ], # 检索到的片段
}
dataset = Dataset.from_dict(data_samples)
score = evaluate(
    dataset = dataset,
    metrics=[answer_correctness,context_recall, context_precision],
    llm=llm,
    )
score.to_pandas()
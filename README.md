# 胸部X光肺炎二分类实验作业
## 项目说明
使用卷积神经网络 CNN 完成胸片正常/肺炎二分类任务。
自行划分训练集、验证集比例 8:2，在独立测试集上完成模型评估。

## 环境
运行平台：Kaggle Notebook GPU
框架：TensorFlow / Keras

## 文件结构
- train.ipynb   ：完整训练与评估代码
- report.md     ：实验报告
- requirements.txt：依赖库
- figures/      ：训练曲线、混淆矩阵结果图

## 模型结构
四层卷积+池化 + 全连接+Dropout，二分类 sigmoid 输出。
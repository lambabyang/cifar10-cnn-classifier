# CIFAR-10 CNN Image Classification

基于 TensorFlow / Keras 的 CIFAR-10 图像分类项目，使用卷积神经网络完成 10 类彩色图像识别，并输出测试集准确率、混淆矩阵和分类报告。

## Project Structure

- `train.py`: 模型训练与评估脚本
- `README.md`: 项目说明与实验结果
- `TASK.md`: 原始任务要求

## Dataset

- 数据集：CIFAR-10
- 加载方式：`keras.datasets.cifar10.load_data()`
- 预处理：像素值标准化到 `[0, 1]`

## Model

当前模型默认配置：

- 卷积块：`[32, 64, 128]`
- 每个卷积块：`Conv2D x2 + MaxPool + BatchNorm`
- 全连接层：`Flatten -> Dense(256) -> Dropout -> Dense(10, softmax)`
- 可选功能：数据增广、卷积块 Dropout、L2 正则、学习率自动调整

## Features

- 支持 Adam、SGD、RMSprop 等优化器
- 支持多优化器对比实验
- 支持数据增广 `--augment`
- 支持卷积层 Dropout `--conv-dropout`
- 支持 L2 正则 `--l2-reg`
- 默认启用 `ReduceLROnPlateau`

## Environment

建议环境：

```bash
pip install tensorflow scikit-learn numpy
```

## Usage

单次训练：

```bash
python train.py --epochs 15 --batch-size 64 --optimizer adam
```

对比多个优化器：

```bash
python train.py --epochs 30 --batch-size 64 --optimizer sgd --learning-rate 0.01 --compare-optimizers adam rmsprop
```

启用数据增广和正则化：

```bash
python train.py --epochs 30 --batch-size 64 --optimizer adam --augment --conv-dropout 0.2 --dropout 0.4 --l2-reg 1e-4
```

## Current Result

一次默认配置实验结果：

- 测试准确率：`0.7919`
- 测试损失：`0.9735`
- 表现较弱类别：`bird`、`cat`
- 表现较好类别：`automobile`、`ship`、`truck`

关键分类指标：

- `bird recall = 0.5730`
- `cat recall = 0.6900`
- `macro avg precision = 0.7983`
- `macro avg recall = 0.7919`
- `macro avg f1-score = 0.7905`

## Optimization Ideas

- 增大模型容量，例如尝试更高的 filters 和更大的 Dense 层
- 增加训练轮数，并继续比较不同优化器
- 使用更强的数据增广策略
- 结合 Dropout 与 L2 正则进一步抑制过拟合

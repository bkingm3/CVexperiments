# 实验六：Inception 网络
## 一、实验目的

本次实验基于 Inception-v3 官方网络架构及其在 ImageNet 上的预训练权重，在 Fashion-MNIST 数据集上完成十类服装图像的分类任务。实验通过直接调用官方 Inception-v3 权重并替换末端分类层，属于典型的迁移学习应用，旨在理解 Inception 网络的结构组成与多分支并联设计思想，并掌握冻结预训练骨干、仅微调分类头的特征提取式迁移学习方法，体会小样本条件下预训练特征对分类效果的帮助。

## 二、实验内容

### 1. 导入必要库

- `torch`：PyTorch 深度学习框架核心库，提供张量操作与 GPU 加速
- `torch.nn`：神经网络模块，包含各类网络层、损失函数与模型定义类
- `torch.nn.functional`：函数式接口，提供激活函数、交叉熵损失等
- `torch.optim`：优化算法模块，提供 Adam 等优化器
- `torch.utils.data.Subset`：按索引抽取数据子集，用于缩减数据规模
- `torchvision`：提供 `datasets` 数据集加载、`transforms` 预处理工具、`models` 官方预训练模型
- `torchsummary`：打印模型结构与每层参数量
- `numpy`：数值计算库，用于随机采样
- `matplotlib.pyplot`：绘制损失与准确率曲线

<img width="319" height="155" alt="屏幕截图 2026-12-03 135058" src="https://github.com/user-attachments/assets/0c3d2938-5cd5-42c9-abd0-e5650c1f2e12" />


### 2. 设置超参数和设备

- `batch_size = 8`：每次迭代处理 8 个样本，相比 16 进一步降低显存峰值，适配 RTX4060 的 8 GB 显存
- `epochs = 8`：训练轮次取 8 轮，配合子集采样控制总计算量
- `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`：有 GPU 时启用 CUDA 加速，无 GPU 时回退 CPU

<img width="424" height="73" alt="屏幕截图 2026-12-03 135157" src="https://github.com/user-attachments/assets/6bfb3cab-c652-4b8e-a4e1-c8cba09feed0" />


### 3. 加载数据

官方 Inception-v3 的标准输入为 299×299 三通道图像，因此先用 `transforms.Compose` 将 Fashion-MNIST 原始的 28×28 单通道图像缩放至 299×299、复制为三通道，并按 ImageNet 统计量做标准化，以匹配预训练权重的分布。
分别下载训练集与测试集并自动应用上述变换。

<img width="548" height="300" alt="屏幕截图 2026-12-03 135456" src="https://github.com/user-attachments/assets/7a16663f-702a-46ac-912e-abf7226ba96e" />


为控制训练成本，随机抽取 1/8 的训练集与 1/8 的测试集用于本次实验，固定随机种子保证结果可复现。

004

### 4. 导入官方模型

加载 Inception-v3 官方模型与默认预训练权重，关闭辅助分类分支以简化训练与评估流程；冻结全部卷积骨干参数，仅将末端全连接层替换为输出 10 个类别的新线性层，优化器只更新分类头参数，从而把显存占用与计算量降到最低。
使用 `summary` 打印模型结构。

<img width="577" height="144" alt="屏幕截图 2026-12-03 135650" src="https://github.com/user-attachments/assets/650fb1d9-e658-486f-bb62-92e0769ecfa0" />


<img width="453" height="209" alt="屏幕截图 2026-12-03 140123" src="https://github.com/user-attachments/assets/95ca717f-8d05-4cf6-85ed-7b44842808e5" />


输出中可看到基础卷积单元与 InceptionA/B/C/D/E 模块交替堆叠，末端替换后的 Linear 层输出维度为 10；全模型约 2513 万参数，其中仅分类头约 2 万参数参与训练。

### 5. 训练及测试

建立列表记录每个 epoch 的测试准确率与平均损失，进入训练循环：切换 `model.train()`，将数据搬至 GPU，梯度清零后前向传播、计算交叉熵损失、反向传播并更新分类头参数。
每轮训练结束后切换 `model.eval()`，在 `torch.no_grad()` 下关闭梯度计算，逐批累积测试损失与预测正确数量，最后计算本轮准确率与平均损失并输出。

<img width="401" height="443" alt="屏幕截图 2026-12-03 140151" src="https://github.com/user-attachments/assets/5d378066-8c44-4763-b5bd-0eb1f6a93991" />


<img width="374" height="422" alt="屏幕截图 2026-12-03 140932" src="https://github.com/user-attachments/assets/fb5dbb50-32bf-47c9-b3b1-44228098af74" />


训练日志如下：

<img width="187" height="142" alt="屏幕截图 2026-12-03 140942" src="https://github.com/user-attachments/assets/bcaa7363-58c3-4587-9a83-c3d6126088c8" />


## 三、实验结果与分析

从 `summary` 输出可以观察到，Inception-v3 由大量 `Conv2d + BatchNorm2d + BasicConv2d` 基础卷积单元与 InceptionA/B/C/D/E 模块交替堆叠构成，基础卷积单元负责提取边缘、纹理等低层特征，Inception 模块通过多条不同尺寸卷积分支并行提取后在通道维拼接，在保持表达能力的同时减少了参数量，末端替换为 10 维线性层以匹配 Fashion-MNIST 的十类任务。本次采用冻结骨干、仅训练分类头的特征提取方式，训练日志显示首轮测试准确率即达到 0.8260，损失为 0.5532，说明预训练骨干已经提供了较好的通用图像特征；随后八轮内损失由 0.5532 平稳下降至 0.3261，准确率由 0.8260 提升至 0.88 附近并趋于收敛，中间出现的小幅回落属于随机子集采样与固定学习率下的正常波动，整体趋势表明模型有效学习了服装类别特征。由于仅训练约 2 万参数的分类头、未对卷积骨干做反向更新，特征表达能力受限于预训练权重，准确率上限低于全参数微调，但训练速度快、显存占用低，在 RTX4060 上即可轻松完成，体现了特征提取式迁移学习在小样本、低算力条件下的实用价值。

## 四、实验心得与总结

通过本次实验，对 Inception-v3 的网络结构与迁移学习的实际应用形成了更直观的认识。在结构层面，`summary` 输出展示了基础卷积模块与多分支 Inception 模块交替出现的设计思路，理解了 Inception 通过并联不同感受野的卷积分支、在增加网络宽度的同时控制参数量的设计理念。在训练层面，冻结预训练骨干、仅替换并训练分类头的做法，使模型在仅使用 1/8 数据、8 个 epoch 的条件下仍快速收敛到约 88% 的准确率，验证了预训练特征在小样本分类任务中的迁移价值；同时也认识到，特征提取方式计算量小、稳定性高，但分类能力受限于冻结的骨干，若需进一步提升精度可在显存充足时放开部分高层卷积层做小学习率微调。实验将 Inception 结构理论与迁移学习操作结合，加深了对卷积特征提取、参数冻结与模型评估流程的理解，为后续更复杂的视觉任务打下基础。

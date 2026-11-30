# FIRS · 联邦学习后门防御

FIRS 研究如何在客户端本地训练阶段通过样本筛查缓解联邦学习中的后门攻击。筛查器融合 ResNet-18 提取的图像特征与按网格计算的像素分布统计量，为样本打分。在图像实验的客户端训练流程中，按配置筛查小批量中的样本，训练使用通过阈值筛查的样本。

实验框架沿用 DBA 的联邦学习设置，支持基于 Dirichlet 分布的非独立同分布（non-IID）数据划分，以及 FedAvg、RFA、FoolsGold、FLTrust、FLDetector、LeadFL 和 FLIP 等对照方法。评测记录干净测试集准确率（ACC）和后门攻击成功率（ASR）。

FIRS 相关论文已被 IEEE ICDM 2026 的 [TrustFL-SIS Workshop](https://modal-unina.github.io/TrustFL-SIS/) 录用。

## 目录结构

```text
main.py                           # 实验入口与联邦训练循环
train.py / test.py                # 客户端训练调度与评估
image_helper.py / image_train.py  # 图像数据加载、样本筛查和本地训练
loan_helper.py / loan_train.py    # Lending Club 数据加载与本地训练
helper.py / config.py             # 聚合、防御方法与实验常量
models/                           # 分类模型与筛查器
utils/                            # 实验 YAML、数据预处理与结果记录
saved_models/                     # 预训练权重与实验记录
gc.py                             # Dirichlet α 实验结果汇总和绘图
```

## 环境依赖

使用 Python 3。图像实验建议使用支持 CUDA 的 GPU。按平台和 CUDA 环境选择配套的 [PyTorch 与 torchvision](https://pytorch.org/get-started/locally/)，然后安装依赖。

```bash
python -m pip install -r requirements.txt
```

## 数据和模型准备

| 数据集 | 准备方式 | 读取位置 |
| --- | --- | --- |
| MNIST | 首次运行时由 torchvision 下载 | `data/MNIST/` |
| CIFAR-10 | 首次运行时由 torchvision 下载 | `data/cifar-10-batches-py/` |
| Tiny ImageNet | 下载 [Tiny ImageNet 200](https://cs231n.stanford.edu/tiny-imagenet-200.zip)，将 `tiny-imagenet-200/` 解压到 `utils/` 后，在仓库根目录运行 `bash utils/process_tiny_data.sh` | `data/tiny-imagenet-200/{train,val}/` |
| Lending Club | 将 [Lending Club Loan Data](https://www.kaggle.com/wendykan/lending-club-loan-data/) 压缩包保存为 `utils/lending-club-loan-data.zip`，在 `utils/` 中运行 `bash process_loan_data.sh` | `data/loan/loan_<州缩写>.csv` |

Tiny ImageNet 脚本会按类别重排验证集，供 torchvision 的 `ImageFolder` 读取。Lending Club 脚本使用压缩包根目录中的 `loan.csv`，按州生成客户端数据。

启用图像样本筛查的配置通过 `prefilter_path` 加载 `saved_models/prefilter/grid_best1.pth`。当 `resumed_model: true` 时，`resumed_model_name` 指定 `saved_models/` 下的全局模型起点。

| 数据集 | 全局模型路径（相对于 `saved_models/`） |
| --- | --- |
| MNIST | `mnist_pretrain/model_last.pt.tar.epoch_10` |
| CIFAR-10 | `cifar_pretrain/model_last.pt.tar.epoch_200` |
| Tiny ImageNet | `tiny_64_pretrain/tiny-resnet.epoch_20` |
| Lending Club | `loan_pretrain/model_last.pt.tar.epoch_9` |

## 运行实验

从仓库根目录启动 Visdom，随后在另一个终端运行所需实验。实验代码连接本地端口 `8102`。

```bash
python -m visdom.server -p 8102
```

```bash
python main.py --params utils/mnist_params.yaml
python main.py --params utils/cifar_params.yaml
python main.py --params utils/tiny_params.yaml
python main.py --params utils/loan_params.yaml
```

前三条命令使用图像样本筛查，MNIST 和 CIFAR-10 使用 FedAvg，Tiny ImageNet 使用 FLTrust。Lending Club 配置使用表格数据上的 DBA 实验流程。若要比较图像防御基线，可选用同一数据集对应的配置。

| 数据集 | FLDetector | LeadFL | FLIP |
| --- | --- | --- | --- |
| MNIST | `utils/mnist_params_fldetector.yaml` | `utils/mnist_params_leadfl.yaml` | `utils/mnist_params_flip.yaml` |
| CIFAR-10 | `utils/cifar_params_fldetector.yaml` | `utils/cifar_params_leadfl.yaml` | `utils/cifar_params_flip.yaml` |
| Tiny ImageNet | `utils/tiny_params_fldetector.yaml` | `utils/tiny_params_leadfl.yaml` | `utils/tiny_params_flip.yaml` |

例如，运行 `python main.py --params utils/cifar_params_fldetector.yaml` 可在 CIFAR-10 上评测 FLDetector。

每次运行在 `saved_models/model_*` 下记录参数快照、日志和逐轮 CSV。用 `test_result.csv` 查看 ACC，用 `posiontest_result.csv` 查看 ASR。汇总 Dirichlet 参数 α 的多组实验时，将每组的两个 CSV 一起放入以 `alpha_0.1`、`alpha_0.3` 等命名的子目录，再运行以下命令。默认取每组的最后一轮，`--mode mean` 汇总各轮均值。

```bash
python gc.py --root ./alpha_runs --out ./alpha_plots
```

## 上游项目与引用

联邦训练与 DBA 威胁评测框架源自 Chulin Xie、Keli Huang、Pin-Yu Chen 和 Bo Li 的 ICLR 2020 工作及其代码。相关实现归原作者所有。[DBA 论文](https://openreview.net/forum?id=rkgyS0VFvr) · [DBA 代码](https://github.com/AI-secure/DBA)

```bibtex
@inproceedings{xie2020dba,
  title     = {DBA: Distributed Backdoor Attacks against Federated Learning},
  author    = {Chulin Xie and Keli Huang and Pin-Yu Chen and Bo Li},
  booktitle = {International Conference on Learning Representations},
  year      = {2020},
  url       = {https://openreview.net/forum?id=rkgyS0VFvr}
}
```

感谢上游实现与基线项目。[backdoor_federated_learning](https://github.com/ebagdasa/backdoor_federated_learning) · [RFA](https://github.com/krishnap25/RFA) · [FoolsGold](https://github.com/DistributedML/FoolsGold)

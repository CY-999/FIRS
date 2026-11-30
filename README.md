# FIRS: Client-Side Sample Screening against Distributed Backdoor Attacks in Federated Learning

FIRS 面向联邦学习中的分布式后门攻击（Distributed Backdoor Attacks, DBA），在客户端本地训练阶段筛查图像样本，以减少可疑样本参与梯度更新。相关论文已被 IEEE ICDM 2026 的 [TrustFL-SIS Workshop](https://modal-unina.github.io/TrustFL-SIS/) 录用。

## Methodology

筛查器将 ResNet-18 提取的图像特征与网格级像素分布特征拼接，通过判别头估计样本的可疑程度。像素分布分支将图像划分为不重叠的网格，在各网格内按通道计算软直方图、均值、标准差、偏度和峰度，再将统计量投影为定长特征。

筛查集成在图像客户端的本地训练流程中。常用配置以 `client_filter: true` 和 `prefilter_apply_to: poisoned` 启用筛查，在 DBA 模拟的本地投毒训练分支中为带触发器的候选样本评分，剔除评分达到 `prefilter_threshold` 的样本。

实验沿用 DBA 联邦学习框架，支持基于 Dirichlet 分布的 non-IID 图像数据划分，并提供 FedAvg、RFA、FoolsGold、FLTrust、FLDetector、LeadFL 和 FLIP 等聚合或防御方法的实验配置。评测指标包括 Clean Accuracy（ACC）和 Attack Success Rate（ASR）。

## Repository Structure

```text
main.py                           # 联邦实验入口
image_helper.py / image_train.py  # 图像数据加载、样本筛查和客户端训练
loan_helper.py / loan_train.py    # Lending Club 数据加载和客户端训练
train.py / test.py                # 训练调度和评估
helper.py / config.py             # 聚合、防御方法和实验常量
models/                           # 分类模型与筛查器
utils/                            # 实验配置、数据预处理和结果记录
saved_models/                     # 预训练权重和实验记录
gc.py                             # Dirichlet α 对照实验汇总与绘图
```

## Installation & Usage

使用 Python 3，根据运行平台和 CUDA 环境安装匹配的 PyTorch 与 torchvision，再安装项目依赖。 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
```

- MNIST 和 CIFAR-10 由 torchvision 在首次运行时下载至 `data/`。
- 下载 Tiny ImageNet 后，将解压出的 `tiny-imagenet-200/` 放入 `utils/`，从仓库根目录运行 `bash utils/process_tiny_data.sh`。脚本将数据移至 `data/tiny-imagenet-200/` 并按类别重排验证集。 [Tiny ImageNet 200](https://cs231n.stanford.edu/tiny-imagenet-200.zip)
- 将含有 `loan.csv` 的 Lending Club 压缩包保存为 `utils/lending-club-loan-data.zip`，在 `utils/` 中运行 `bash process_loan_data.sh`，生成 `data/loan/loan_<州缩写>.csv`。 [Lending Club Loan Data](https://www.kaggle.com/wendykan/lending-club-loan-data/)

图像筛查配置通过 `prefilter_path` 读取 `saved_models/prefilter/grid_best1.pth`。下表的全局权重路径相对于 `saved_models/`，由各配置中的 `resumed_model_name` 指定。

| 数据集 | 实验配置 | 全局预训练权重 |
| --- | --- | --- |
| MNIST | `utils/mnist_params.yaml` | `mnist_pretrain/model_last.pt.tar.epoch_10` |
| CIFAR-10 | `utils/cifar_params.yaml` | `cifar_pretrain/model_last.pt.tar.epoch_200` |
| Tiny ImageNet | `utils/tiny_params.yaml` | `tiny_64_pretrain/tiny-resnet.epoch_20` |
| Lending Club | `utils/loan_params.yaml` | `loan_pretrain/model_last.pt.tar.epoch_9` |

从仓库根目录启动 Visdom，再在另一终端运行实验。下例分别使用 CIFAR-10 筛查配置和 FLDetector 对照配置。MNIST 与 Tiny ImageNet 同样提供以 `_fldetector.yaml`、`_leadfl.yaml` 和 `_flip.yaml` 结尾的对照配置。

```bash
python -m visdom.server -p 8102
```

```bash
python -X utf8 main.py --params utils/cifar_params.yaml
python -X utf8 main.py --params utils/cifar_params_fldetector.yaml
```

实验在 `saved_models/model_*` 下记录配置、日志和逐轮结果。`test_result.csv` 记录 ACC，`posiontest_result.csv` 记录 ASR。比较不同 Dirichlet α 时，将各组的两个 CSV 放入对应的 `alpha_*` 子目录，再运行汇总脚本。默认取各组最后一轮，`--mode mean` 取各轮均值。

```bash
python gc.py --root ./alpha_runs --out ./alpha_plots
```

## Acknowledgements

联邦训练与攻击模拟沿用 Chulin Xie、Keli Huang、Pin-Yu Chen 和 Bo Li 在 ICLR 2020 发表的 DBA 框架，相关实现的版权归原作者所有。 [DBA: Distributed Backdoor Attacks against Federated Learning](https://openreview.net/forum?id=rkgyS0VFvr) · [DBA 代码](https://github.com/AI-secure/DBA)

感谢相关上游项目。 [backdoor_federated_learning](https://github.com/ebagdasa/backdoor_federated_learning) · [RFA](https://github.com/krishnap25/RFA) · [FoolsGold](https://github.com/DistributedML/FoolsGold)

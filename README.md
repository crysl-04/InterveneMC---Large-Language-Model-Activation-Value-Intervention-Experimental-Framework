# InterveneMC - 大语言模型激活值干预实验框架

## 项目简介

**InterveneMC** 是一个专注于大语言模型（LLM）内部机制分析与干预的研究框架。本项目通过提取和分析 Transformer 模型的激活值，使用方向向量（如语义中心 COM - Center of Mass）对模型进行干预，以改善模型在多选任务（Multiple Choice Task）上的表现，特别是减少幻觉（Hallucination）问题。

### 核心功能

1. **激活值提取**：从 Qwen2.5-0.5B-Instruct 模型中提取各层、各注意力头的激活特征
2. **方向向量计算**：计算语义中心（COM）方向向量，用于识别真实选项与幻觉选项的差异
3. **模型干预**：在模型推理过程中对指定层和注意力头进行激活值干预
4. **效果评估**：通过 K-Fold 交叉验证评估干预前后模型性能变化

### 技术特点

- 支持灵活的层和注意力头选择
- 可调节的干预强度（alpha 参数）
- 完整的实验流程自动化脚本
- 详细的实验结果记录和日志

---

# 实验环境说明与运行指南

### 环境配置

请按照以下步骤配置实验环境：

```bash
pip install -r requirements.txt
pip install git+https://github.com/davidbau/baukit.git
```

### 下载模型
1、使用的是 Qwen 的指令微调模型 Qwen2.5-0.5B-Instruct，可以使用 get_model.py 代码下载并保存模型到本地
2、通过 get_sentence_transformers.py 下载 paraphrase-MiniLM-L6-v2 模型

### 计算资源

* **CPU**：10 核心
* **内存**：30 GB
* **存储**：

  * 系统盘：50 GB
  * 缓存盘：50 GB
* **运算卡**：RTX 4090D × 1（独享）
* **网络带宽**：

  * 上行：5 MB/s
  * 下行：5 MB/s
* **计算节点**：`4090D-node87`
* **镜像信息**：

  * 框架：PyTorch 2.5.1
  * Python：3.12
  * Toolkit：12.4



### 干预实验流程说明

##### Step 1: 获取模型激活值（get_activations.py）

执行以下命令获取模型在多选任务上的激活值：

```bash
python get_activations.py \
    --dataset_path data/mc_task.json \
    --mc_version mc2 \
    --device cuda
```

###### 功能说明
加载 Qwen 模型，对每个选项提取各层各头的激活值，用于后续干预分析。

###### 输出文件

| 文件名                  | 内容说明                                                                 |
|-------------------------|-------------------------------------------------------------------------|
| qwen_mc2_layer_wise.npy | 每一层整体的激活特征                                                     |
| qwen_mc2_head_wise.npy  | 每个注意力头的激活特征，维度为 `[样本数, 层数, 头数, 维度]`               |
| qwen_mc2_labels.npy     | 每个样本是否为真实选项（1 表示真实，0 表示幻觉）                           |

---

##### Step 2: 运行干预实验（val5.py）

运行如下命令以进行干预实验：

```bash
python val5.py \
    --model_dir models/models--Qwen--Qwen2.5-0.5B-Instruct \
    --dataset_name mc2 \
    --num_heads 5 \
    --num_fold 5 \
    --val_ratio 0.1 \
    --use_center_of_mass \
    --alpha 0.5 \
    --target_layers 4 8 12 \
    --device cuda \
    --seed 42 \
    --save_path results/intervention_result.json
```

###### 参数说明

| 参数                | 含义                                                                 |
|---------------------|----------------------------------------------------------------------|
| model_dir           | 模型路径，默认为 `models/models--Qwen--Qwen2.5-0.5B-Instruct`         |
| dataset_name        | 数据集名称（如 `mc2`），用于读取 `data/{dataset_name}.json` 及相关激活特征 |
| num_heads           | 干预中选择的 Top-K 注意力头数量                                       |
| num_fold            | K-Fold 验证的折数                                                     |
| val_ratio           | 训练集中用于验证的比例                                               |
| use_center_of_mass  | 是否使用语义中心（COM）方向进行干预                                   |
| alpha               | 干预强度，值越大干预越强                                             |
| target_layers       | 指定干预的 Transformer 层，例如 `--target_layers 4 8 12`，不指定则默认干预所有层 |
| device              | 计算设备，例如 `cuda` 或 `cpu`                                        |
| seed                | 随机种子，确保实验可复现                                             |
| save_path           | 最终结果（包含平均性能与示例）的保存路径（JSON 格式）                 |



### 基础实验运行

> 如遇脚本无法执行，请先赋予脚本可执行权限：

```bash
chmod +x run_baseline.sh
```

### 执行以下命令以开始运行基础实验：

#### 一键运行所有实验：
```bash
./run_all_experiments_v2.sh
```


#### 分别运行各个实验组件：
```
./run_baseline.sh
./run_all_layers.sh
./run_alpha.sh
./run_different_hidden_states.sh
```

### 执行以下命令以开始运行应用新算法实验：
./run_new_algorithm.sh
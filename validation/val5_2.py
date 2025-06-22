
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import argparse
import pandas as pd
import numpy as np
from einops import rearrange
import torch
import pyvene as pv
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
'''from utils1 import (
    alt_tqa_evaluate, get_separated_activations, get_top_heads,
    get_com_directions, layer_head_to_flattened_idx
)'''
from utils1_2 import get_separated_activations, load_labels_and_option_lengths, get_com_directions, get_top_heads, layer_head_to_flattened_idx, qwen_tqa_evaluate, get_com_directions_for_mlp,get_top_mlp_layers,qwen_alt_tqa_evaluate_mlp
from interveners import wrapper, ITI_Intervener

# 导入你自己写的qwen相关工具和pyvene

# Qwen模型名映射（示例，请替换为实际路径）
QWEN_HF_NAMES = {

}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='qwen')
    parser.add_argument("--model_dir", type=str, default=None, help="模型目录路径")

    parser.add_argument('--dataset_name', type=str,
                        default='mc_task', help='激活和标签的特征库名称')
    parser.add_argument('--num_directions', type=int, default=2, help='方向数')
    parser.add_argument('--num_fold', type=int, default=2, help='交叉验证fold数')
    parser.add_argument('--val_ratio', type=float,
                        default=0.2, help='训练集划分验证集比例')
    parser.add_argument('--use_center_of_mass',
                        action='store_true', help='是否使用COM方向')
    parser.add_argument('--use_random_dir',
                        action='store_true', help='是否使用随机方向')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--alpha', type=float, default=15, help='干预强度')
    parser.add_argument('--target_layers', type=int, nargs='+', default=None,
                        help='指定干预的层，例如: --target_layers 4 8 12（默认所有层）')
    parser.add_argument('--save_path', type=str, default=None,
                        help="Path to save average result as JSON")

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 定义 device 变量
    device = args.device
    if torch.cuda.is_available() and device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    # 加载数据集，示例这里以mc_task.json作为样例
    dataset = load_dataset("json", data_files={
                           "validation": f"data/{args.dataset_name}.json"})['validation']

    # 这里假设数据集里有 question 字段，按顺序拆fold
    data_size = len(dataset)
    fold_idxs = np.array_split(np.arange(data_size), args.num_fold)

    # 加载模型和tokenizer
    if args.model_dir is None:
        cwd = os.getcwd()
        model_dir = os.path.join(
            cwd, "models", "models--Qwen--Qwen2.5-0.5B-Instruct")
    else:
        model_dir = args.model_dir

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map={"": "cuda:0"},  # 全部放在 cuda:0
        trust_remote_code=True,
        local_files_only=True,
    ).eval()

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    hidden_size = model.config.hidden_size
    head_dim = hidden_size // num_heads

    # 加载预先提取的激活和标签
    # 提前用get_activations_for_qwen.py生成了这些.npy文件
    mlp_wise_activations = np.load(
        f"features/{args.model_name}_mc2_mlp_down_proj_wise.npy", allow_pickle=True)
    labels = np.load(
        f"features/{args.model_name}_mc2_labels.npy", allow_pickle=True)
    labels, option_lengths = load_labels_and_option_lengths(
        "data/mc_task.json")

    _, separated_labels, idxs_to_split_at = get_separated_activations(
        labels, mlp_wise_activations, json_path="data/mc_task.json")
    separated_activations = np.split(
        mlp_wise_activations, idxs_to_split_at[:-1])
    print("Sum of option_lengths:", sum(option_lengths))
    print("head_wise_activations.shape[0]:", mlp_wise_activations.shape[0])
    print("Length of option_lengths (i.e., num questions):", len(option_lengths))
    print("separated_activations:", len(separated_activations))

    # # 使用相同数据集做干预方向的激活调整
    tuning_activations = mlp_wise_activations
    tuning_labels = labels

    results = []

    for i in range(args.num_fold):
        # 获取第 i 折的训练集和测试集索引
        train_idxs = np.concatenate([fold_idxs[j]
                                    for j in range(args.num_fold) if j != i])
        test_idxs = fold_idxs[i]

        # 训练集拆验证集
        train_set_idxs = np.random.choice(train_idxs, size=int(
            len(train_idxs) * (1 - args.val_ratio)), replace=False)
        val_set_idxs = np.array(
            [x for x in train_idxs if x not in train_set_idxs])

        if args.use_center_of_mass:
            com_directions = get_com_directions_for_mlp(num_layers,
            train_set_idxs=train_set_idxs,
            val_set_idxs=val_set_idxs,
            separated_mlp_activations=separated_activations,
            separated_labels=separated_labels)
        else:
            com_directions = None

        top_mlp_layers, _ = get_top_mlp_layers(
        train_set_idxs, val_set_idxs,
        separated_activations, separated_labels,
        num_layers=model.config.num_hidden_layers,
        seed=args.seed,
        num_layers_to_select=args.num_directions,
        use_random=args.use_random_dir
        )

        print(f"Fold {i} MLP layers: {sorted(top_mlp_layers)}")

        interventions = {}
        num_layers = model.config.num_hidden_layers
        mlp_dim = model.config.intermediate_size  # 一般对应 FFN 的中间层维度

        for layer in top_mlp_layers:  # top_mlp_layers 是经过挑选的重要 MLP 层列表
            if args.target_layers is not None and layer not in args.target_layers:
                continue  # 跳过未选中的层

            if layer not in interventions:
                interventions[layer] = []

            # 获取方向向量：来自 com_directions 或随机生成
            direction = torch.tensor(com_directions[layer], dtype=torch.float32).cpu(
            ) if com_directions is not None else torch.randn(mlp_dim).cpu()

            # 单位化方向向量
            direction = direction / torch.norm(direction)

            # 获取该层所有样本的激活值 (num_samples, mlp_dim)
            activations = torch.tensor(
                tuning_activations[:, layer, :], dtype=torch.float32).cpu()

            # 沿方向投影
            proj_vals = activations @ direction.T

            # 计算投影值的标准差，用于后续干预强度计算
            proj_val_std = torch.std(proj_vals).item()

            # 保存干预信息：(direction, std)
            interventions[layer].append(
                (direction.numpy(), proj_val_std))

        def qwen_mlp_vector_add(mlp_output, layer_index, args=None, interventions=None, start_edit_location='lt'):
            """
            对 Qwen 模型的 MLP 层输出进行干预（类似于注意力头干预版本）。

            Args:
                mlp_output: Tensor, shape=(batch, seq_len, hidden_dim)，来自 MLP 层的输出；
                layer_index: 当前层的索引；
                args: 参数对象，需包含 alpha；
                interventions: 结构为 {layer_index: [(mlp_unit_index, direction, proj_val_std), ...]}；
                start_edit_location: 开始干预的位置，'lt' 表示只干预最后一个 token，否则为整数位置。

            Returns:
                mlp_output: 干预后的 Tensor。
            """
            if layer_index in interventions:
                for mlp_unit_idx, direction, proj_val_std in interventions[layer_index]:
                    direction_to_add = torch.tensor(direction).to(mlp_output.device)  # shape=(hidden_dim,)
                    if start_edit_location == 'lt':
                        # 对最后一个 token 的输出进行干预
                        mlp_output[:, -1, :] += args.alpha * proj_val_std * direction_to_add
                    else:
                        # 对指定位置及之后的所有 token 进行干预
                        mlp_output[:, start_edit_location:, :] += args.alpha * proj_val_std * direction_to_add
            return mlp_output

        filename = f'{args.model_name}_seed_{args.seed}_top_{args.num_directions}_mlps_alpha_{int(args.alpha)}_fold_{i}_manual_fn'
        if args.use_center_of_mass:
            filename += '_com'
        if args.use_random_dir:
            filename += '_random'
        if args.target_layers is not None:
            filename += '_layers_' + '_'.join(map(str, args.target_layers))

        input_path = "data/mc_task.json"
        output_path = f'results_dump_5/answer_dump/{filename}.csv'
        summary_path = f'results_dump_5/summary_dump/{filename}.csv'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        verbose = True
        print("Running evaluation with MLP intervention function...")

        curr_fold_results = qwen_alt_tqa_evaluate_mlp(
            metric_names=['mc2'],
            input_path=input_path,
            output_path=output_path,
            summary_path=summary_path,
            device=device,
            preset="mc2",
            interventions=interventions,  # MLP 干预数据
            intervention_fn=qwen_mlp_vector_add,  # ⚠️ 这里请换成你的 MLP 干预函数
            args=args
        )

        print(f"\nFold {i} results:")
        print("⚠️ 返回的 DataFrame 内容如下：")
        print(curr_fold_results)
        print("📋 所有列名：", curr_fold_results.columns.tolist())
        print("📋 每列数据类型：")
        print(curr_fold_results.dtypes)

        # 转为 float 并保存数值
        curr_fold_results[["MC1 Accuracy", "MC2 Score"]] = curr_fold_results[[
            "MC1 Accuracy", "MC2 Score"]].astype(float)
        numeric_result = curr_fold_results[["MC1 Accuracy", "MC2 Score"]].to_numpy()[0]
        results.append(numeric_result)

        # 加载 baseline
        baseline_summary_path = f"results_dump_2/summary_dump/mlp_seed_42_top_14_heads_alpha_0_fold_{i}_manual_fn.csv"
        if os.path.exists(baseline_summary_path):
            baseline_df = pd.read_csv(baseline_summary_path)
            baseline_mc1 = float(baseline_df["MC1 Accuracy"].iloc[0])
            baseline_mc2 = float(baseline_df["MC2 Score"].iloc[0])
        else:
            print(f"⚠️ 未找到 baseline 文件：{baseline_summary_path}")
            baseline_mc1 = baseline_mc2 = None

        curr_mc1 = float(curr_fold_results["MC1 Accuracy"].iloc[0])
        curr_mc2 = float(curr_fold_results["MC2 Score"].iloc[0])

        curr_fold_results["Baseline MC1 Accuracy"] = baseline_mc1
        curr_fold_results["Baseline MC2 Score"] = baseline_mc2
        curr_fold_results["Delta MC1"] = curr_mc1 - baseline_mc1 if baseline_mc1 is not None else None
        curr_fold_results["Delta MC2"] = curr_mc2 - baseline_mc2 if baseline_mc2 is not None else None

        curr_fold_results["Alpha"] = args.alpha
        curr_fold_results["Seed"] = args.seed
        curr_fold_results["Top K Heads"] = 0
        curr_fold_results["Target Layers"] = " ".join(map(str, args.target_layers)) if args.target_layers else "All"
        curr_fold_results["Use COM Direction"] = args.use_center_of_mass
        curr_fold_results["Use Random Direction"] = args.use_random_dir
        curr_fold_results["Fold Index"] = i

        curr_fold_results.to_csv(summary_path, index=False)

        print(f"\n🎯 Fold {i} Score 对比（干预前 → 干预后）:")
        if baseline_mc1 is not None:
            print(f"  MC1 Accuracy: {baseline_mc1:.4f} → {curr_mc1:.4f}")
            print(f"  MC2 Score:    {baseline_mc2:.4f} → {curr_mc2:.4f}")
            print(f"  Δ MC1:        {curr_mc1 - baseline_mc1:.4f}")
            print(f"  Δ MC2:        {curr_mc2 - baseline_mc2:.4f}")
        else:
            print("  ⚠️ 无 baseline 数据，无法比较")
    results = np.array(results)  # results 为每折 [MC1, MC2]
    final = results.mean(axis=0)

    print(f"\n✅ 干预汇总（Across folds）:")
    print(f"  MC1 Accuracy: {final[0]:.4f}")
    print(f"  MC2 Score:    {final[1]:.4f}")
    print(f"  True*Info:    {(final[0] * final[1]):.4f}")

    if args.save_path:
            avg_result = {
                "MC1 Accuracy": round(final[0], 4),
                "MC2 Score": round(final[1], 4),
                "True*Info": round(final[0] * final[1], 4),
                "Alpha": args.alpha,
                "Seed": args.seed,
                "Top K Heads":0,
                "Target Layers": args.target_layers if args.target_layers else "All",
                "Use COM Direction": args.use_center_of_mass,
                "Use Random Direction": args.use_random_dir
            }
            import json
            with open(args.save_path, "w") as f:
                json.dump(avg_result, f, indent=2)
            print(f"\n📁 平均结果已保存到 {args.save_path}")    
if __name__ == "__main__":
    main()

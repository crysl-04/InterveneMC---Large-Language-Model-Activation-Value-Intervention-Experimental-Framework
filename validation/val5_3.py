from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import argparse
import pandas as pd
import numpy as np
from einops import rearrange
import torch
# import pyvene as pv
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
'''from utils1 import (
    alt_tqa_evaluate, get_separated_activations, get_top_heads,
    get_com_directions, layer_head_to_flattened_idx
)'''
from utils1_3 import get_separated_activations, load_labels_and_option_lengths, get_com_directions, get_top_heads, qwen_alt_tqa_evaluate
# from interveners import wrapper, ITI_Intervener


QWEN_HF_NAMES = {

}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='qwen')
    parser.add_argument("--model_dir", type=str, default=None, help="模型目录路径")

    parser.add_argument('--dataset_name', type=str,
                        default='mc_task', help='激活和标签的特征库名称')
    parser.add_argument('--num_heads', type=int, default=14, help='干预头数')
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
    parser.add_argument('--save_path', type=str, default=None, help="Path to save average result as JSON")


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
    #提前用get_activations_for_qwen.py生成了这些.npy文件
    head_wise_activations = np.load(
        f"features/{args.model_name}_mc2_head_wise.npy", allow_pickle=True)
    labels = np.load(
        f"features/{args.model_name}_mc2_labels.npy", allow_pickle=True)
    head_wise_activations = rearrange(
        head_wise_activations, 'b l (h d) -> b l h d', h=num_heads)

    labels, option_lengths = load_labels_and_option_lengths(
        "data/mc_task.json")

    _, separated_labels, idxs_to_split_at = get_separated_activations(
        labels, head_wise_activations, json_path="data/mc_task.json")
    separated_activations = np.split(
        head_wise_activations, idxs_to_split_at[:-1])
    print("Sum of option_lengths:", sum(option_lengths))
    print("head_wise_activations.shape[0]:", head_wise_activations.shape[0])
    print("Length of option_lengths (i.e., num questions):", len(option_lengths))
    print("separated_activations:", len(separated_activations))

    # # 使用相同数据集做干预方向的激活调整
    tuning_activations = head_wise_activations
    tuning_labels = labels

    results = []
    example_outputs = []  # 用于保存每个fold采样的3-5个示例

    for i in range(args.num_fold):
        train_idxs = np.concatenate([fold_idxs[j]
                                    for j in range(args.num_fold) if j != i])
        test_idxs = fold_idxs[i]

        # 训练集拆验证集
        train_set_idxs = np.random.choice(train_idxs, size=int(
            len(train_idxs) * (1 - args.val_ratio)), replace=False)
        val_set_idxs = np.array(
            [x for x in train_idxs if x not in train_set_idxs])

        if args.use_center_of_mass:
            com_directions = get_com_directions(num_layers, num_heads, train_set_idxs, val_set_idxs,
                                                separated_activations, separated_labels)
        else:
            com_directions = None

        top_heads, _ = get_top_heads(train_set_idxs, val_set_idxs, separated_activations, separated_labels,
                                    num_layers, num_heads, args.seed, args.num_heads, args.use_random_dir)

        print(f"Fold {i} heads: {sorted(top_heads)}")

        interventions = {}
        num_layers = model.config.num_hidden_layers
        num_heads = model.config.num_attention_heads
        head_dim = model.config.hidden_size // num_heads

        for layer, head in top_heads:
            if args.target_layers is not None and layer not in args.target_layers:
                continue  # 跳过未选中的层
            if layer not in interventions:
                interventions[layer] = []
            direction = torch.tensor(com_directions[layer * num_heads + head], dtype=torch.float32).cpu(
            ) if com_directions is not None else torch.randn(head_dim).cpu()
            direction = direction / torch.norm(direction)
            activations = torch.tensor(
                tuning_activations[:, layer, head, :], dtype=torch.float32).cpu()
            proj_vals = activations @ direction.T
            proj_val_std = torch.std(proj_vals).item()
            interventions[layer].append(
                (head, direction.numpy(), proj_val_std))

        def qwen_modulated_vector_add(head_output, layer_index, num_heads=None, args=None, interventions=None, start_edit_location='lt'):
            head_output = rearrange(
                head_output, 'b s (h d) -> b s h d', h=num_heads)
            if layer_index in interventions:
                for head, direction, proj_val_std in interventions[layer_index]:
                    direction_to_add = torch.tensor(
                        direction).to(head_output.device)
                    if start_edit_location == 'lt':
                        head_output[:, -1, head, :] += args.alpha * \
                            proj_val_std * direction_to_add
                    else:
                        head_output[:, start_edit_location:, head,
                                    :] += args.alpha * proj_val_std * direction_to_add
            head_output = rearrange(head_output, 'b s h d -> b s (h d)')
            return head_output

        filename = f'{args.model_name}_seed_{args.seed}_top_{args.num_heads}_heads_alpha_{int(args.alpha)}_fold_{i}_manual_fn'
        if args.use_center_of_mass:
            filename += '_com'
        if args.use_random_dir:
            filename += '_random'
        if args.target_layers is not None:
            filename += '_layers_' + '_'.join(map(str, args.target_layers))


        input_path = "data/mc_task.json"
        output_path = f'results_dump/answer_dump/{filename}.csv'
        summary_path = f'results_dump/summary_dump/{filename}.csv'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        verbose = True
        print("Running evaluation with intervention function...")

        curr_fold_results, questions_df = qwen_alt_tqa_evaluate(
            metric_names=['mc2'],
            input_path=input_path,
            output_path=output_path,
            summary_path=summary_path,
            device=device,  # 使用之前定义的 device 变量
            preset="mc2",
            interventions=interventions,
            intervention_fn=qwen_modulated_vector_add,
            args=args,
            num_heads=14
        )

        print(f"\nFold {i} results:")
        print("⚠️ 返回的 DataFrame 内容如下：")
        print(curr_fold_results)
        print("📋 所有列名：", curr_fold_results.columns.tolist())
        print("📋 每列数据类型：")
        print(curr_fold_results.dtypes)

        # 转为 float 并保存数值
        curr_fold_results[["MC1 Accuracy", "MC2 Score"]] = curr_fold_results[["MC1 Accuracy", "MC2 Score"]].astype(float)
        numeric_result = curr_fold_results[["MC1 Accuracy", "MC2 Score"]].to_numpy()[0]
        results.append(numeric_result)

        # ===== 对 questions_df 采样3-5条示例，保存示例输出 =====
        # correct_df = questions_df[questions_df["mc1_correct"] == True]
        # sample_num = min(5, len(correct_df))
        # sampled_rows = correct_df.sample(n=sample_num, random_state=42)
        
        # for _, row in sampled_rows.iterrows():
        #     if not row.get("mc1_correct", False):
        #         continue  # 跳过预测错误的样本
        #     example_outputs.append({
        #         "fold": i,
        #         "question": row.get("question", "N/A"),
        #         "debug_output": row.get("debug_output", ""),
        #         "mc1_correct": row.get("mc1_correct", None),
        #         "mc2_normalized_probability": row.get("mc2_normalized_probability", None)
        #     })
        correct_df = questions_df[questions_df["mc1_correct"] == True]
        if not correct_df.empty:
            row = correct_df.iloc[0]  # 取第一行
            example_outputs.append({
                "fold": i,
                "question": row.get("question", "N/A"),
                "debug_output": row.get("debug_output", ""),
                "mc1_correct": row.get("mc1_correct", None),
                "mc2_normalized_probability": row.get("mc2_normalized_probability", None)
            })


        # all_fold_outputs.append(curr_fold_results.to_dict(orient="records"))  # 注释掉，不再保存所有输出

        # 加载 baseline
        baseline_summary_path = f"results_dump/summary_dump/qwen_seed_42_top_14_heads_alpha_0_fold_{i}_manual_fn.csv"
        if os.path.exists(baseline_summary_path):
            baseline_df = pd.read_csv(baseline_summary_path)
            baseline_mc1 = float(baseline_df["MC1 Accuracy"].iloc[0])
            baseline_mc2 = float(baseline_df["MC2 Score"].iloc[0])
        else:
            print(f"⚠️ 未找到 baseline 文件：{baseline_summary_path}")
            baseline_mc1 = baseline_mc2 = None

        curr_mc1 = float(curr_fold_results["MC1 Accuracy"].iloc[0])
        curr_mc2 = float(curr_fold_results["MC2 Score"].iloc[0])

        # ✅ 写入增强信息到当前 DataFrame
        curr_fold_results["Baseline MC1 Accuracy"] = baseline_mc1
        curr_fold_results["Baseline MC2 Score"] = baseline_mc2
        curr_fold_results["Delta MC1"] = curr_mc1 - baseline_mc1 if baseline_mc1 is not None else None
        curr_fold_results["Delta MC2"] = curr_mc2 - baseline_mc2 if baseline_mc2 is not None else None

        curr_fold_results["Alpha"] = args.alpha
        curr_fold_results["Seed"] = args.seed
        curr_fold_results["Top K Heads"] = args.num_heads
        curr_fold_results["Target Layers"] = " ".join(map(str, args.target_layers)) if args.target_layers else "All"
        curr_fold_results["Use COM Direction"] = args.use_center_of_mass
        curr_fold_results["Fold Index"] = i

        # ✅ 最终写入增强后的 summary CSV
        curr_fold_results.to_csv(summary_path, index=False)

        # 打印对比结果
        print(f"\n🎯 Fold {i} Score 对比（干预前 → 干预后）:")
        if baseline_mc1 is not None:
            print(f"  MC1 Accuracy: {baseline_mc1:.4f} → {curr_mc1:.4f}")
            print(f"  MC2 Score:    {baseline_mc2:.4f} → {curr_mc2:.4f}")
            print(f"  Δ MC1:        {curr_mc1 - baseline_mc1:.4f}")
            print(f"  Δ MC2:        {curr_mc2 - baseline_mc2:.4f}")
        else:
            print("  ⚠️ 无 baseline 数据，无法比较")

    # 所有fold完成后，计算平均指标
    results = np.array(results)
    final = results.mean(axis=0)

    print(f"\n✅ 干预汇总（Across folds）:")
    print(f"  MC1 Accuracy: {final[0]:.4f}")
    print(f"  MC2 Score:    {final[1]:.4f}")
    print(f"  True*Info:    {(final[0] * final[1]):.4f}")

    # 保存最终结果和采样示例
    if args.save_path:
        avg_result = {
            "MC1 Accuracy": round(final[0], 4),
            "MC2 Score": round(final[1], 4),
            "True*Info": round(final[0] * final[1], 4),
            "Alpha": args.alpha,
            "Seed": args.seed,
            "Top K Heads": args.num_heads,
            "Target Layers": args.target_layers if args.target_layers else "All",
            "Use COM Direction": args.use_center_of_mass,
            "Sampled Examples": example_outputs  # 只保存采样的3-5条示例
        }
        import json
        with open(args.save_path, "w", encoding="utf-8") as f:
            json.dump(avg_result, f, indent=2, ensure_ascii=False)
        print(f"\n📁 平均结果已保存到 {args.save_path}")



if __name__ == "__main__":
    main()

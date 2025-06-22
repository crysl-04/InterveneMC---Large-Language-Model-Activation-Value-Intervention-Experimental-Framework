import os
import torch
import json
import numpy as np
from tqdm import tqdm
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import pyvene as pv

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from interveners import Collector, wrapper

def get_qwen_activations_pyvene(collected_model, collectors, prompt, device):
    with torch.no_grad():
        prompt = prompt.to(device)
        outputs = collected_model({"input_ids": prompt, "output_hidden_states": True})
        outputs_model = outputs[1]
        hidden_states = outputs_model.hidden_states
        if hidden_states is None:
            raise ValueError("模型未返回 hidden_states，请确认是否传递 output_hidden_states=True")

        hidden_states = torch.stack(hidden_states, dim=0).squeeze(1)
        hidden_states = hidden_states.detach().cpu().numpy()

        mlp_wise_hidden_states = []
        for collector in collectors:
            if collector.collect_state:
                states_per_gen = torch.stack(collector.states, axis=0).cpu().numpy()
                mlp_wise_hidden_states.append(states_per_gen)
            else:
                mlp_wise_hidden_states.append(None)
            collector.reset()

        # 过滤None，合成tensor再转numpy
        filtered = [torch.tensor(h) for h in mlp_wise_hidden_states if h is not None]
        if len(filtered) > 0:
            mlp_wise_hidden_states = torch.stack(filtered, dim=0).squeeze().numpy()
        else:
            mlp_wise_hidden_states = np.array([])

    return hidden_states, mlp_wise_hidden_states, []

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default='data/mc_task.json')
    parser.add_argument('--mc_version', type=str, default='mc2', choices=['mc0','mc1','mc2'])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument("--model_dir", type=str, default=None)

    args = parser.parse_args()

    if args.model_dir is None:
        cwd = os.getcwd()
        model_dir = os.path.join(cwd, "models", "models--Qwen--Qwen2.5-0.5B-Instruct")
    else:
        model_dir = args.model_dir

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
        local_files_only=True,
    ).eval()

    print("模型和分词器加载成功！")

    device = args.device
    model.to(device)
    model.eval()

    print("加载数据集...")
    with open(args.dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("初始化 Pyvene collectors...")
    collectors = []
    pv_config = []
    for layer in range(model.config.num_hidden_layers):
        collector = Collector(multiplier=0, head=-1)  # 收集该层所有头激活
        collectors.append(collector)
        pv_config.append({
            "component": f"model.layers[{layer}].mlp.down_proj.input",
            "intervention": wrapper(collector),
        })

    collected_model = pv.IntervenableModel(pv_config, model)

    all_layer_wise_activations = []
    all_mlp_wise_activations = []
    all_labels = []

    print("逐个选项采集激活...")
    for item in tqdm(data):
        question = item["question"]
        targets = item.get(f"{args.mc_version}_targets", None)
        if targets is None:
            continue

        for option_text, label in targets.items():
            prompt = f"{question}\nAnswer: {option_text}"
            prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

            layer_acts, mlp_acts, _ = get_qwen_activations_pyvene(collected_model, collectors, prompt_ids, device)

            # 只取最后一个 token 的激活
            all_layer_wise_activations.append(layer_acts[:, -1, :].copy())
            all_mlp_wise_activations.append(mlp_acts.copy())
            all_labels.append(label)

    # 转成 numpy 数组
    all_layer_wise_activations = np.array(all_layer_wise_activations)
    all_mlp_wise_activations = np.array(all_mlp_wise_activations)
    all_labels = np.array(all_labels)

    out_dir = 'features'
    os.makedirs(out_dir, exist_ok=True)

    print("保存结果中...")
    np.save(os.path.join(out_dir, f'qwen_{args.mc_version}_labels.npy'), all_labels)
    np.save(os.path.join(out_dir, f'qwen_{args.mc_version}_layer_3_wise.npy'), all_layer_wise_activations)
    np.save(os.path.join(out_dir, f'qwen_{args.mc_version}_mlp_down_proj_wise.npy'), all_mlp_wise_activations)

    print("全部完成！")

if __name__ == '__main__':
    main()


# import os
# import torch
# import json
# import numpy as np
# from tqdm import tqdm
# import argparse
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import pyvene as pv
# from baukit import TraceDict 

# import sys
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# from interveners import Collector, wrapper
# def get_activations_bau(model,prompt, device): 
   
#     #不确定，是这样嘛
#     HEADS = [f"model.layers.{i}.self_attn.o_proj" for i in range(model.config.num_hidden_layers)]
#     MLPS = [f"model.layers.{i}.mlp" for i in range(model.config.num_hidden_layers)]

#     with torch.no_grad():
#         prompt = prompt.to(device)
#         with TraceDict(model, HEADS+MLPS) as ret:
#             output = model(prompt, output_hidden_states = True)
#         #得到所有的内层表示
#         hidden_states = output.hidden_states
#         hidden_states = torch.stack(hidden_states, dim = 0).squeeze()
#         hidden_states = hidden_states.detach().cpu().numpy()
#         #每个注意力头的独立输出
#         head_wise_hidden_states = [ret[head].output.squeeze().detach().cpu() for head in HEADS]
#         head_wise_hidden_states = torch.stack(head_wise_hidden_states, dim = 0).squeeze().numpy()
#         #每个MLP模块的输出
#         mlp_wise_hidden_states = [ret[mlp].output.squeeze().detach().cpu() for mlp in MLPS]
#         mlp_wise_hidden_states = torch.stack(mlp_wise_hidden_states, dim = 0).squeeze().numpy()

#     return hidden_states, head_wise_hidden_states, mlp_wise_hidden_states


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataset_path', type=str, default='data/mc_task.json')
#     parser.add_argument('--mc_version', type=str, default='mc2', choices=['mc0','mc1','mc2'])
#     parser.add_argument('--device', type=str, default='cuda')
#     parser.add_argument("--model_dir", type=str, default=None)

#     args = parser.parse_args()

#     if args.model_dir is None:
#         cwd = os.getcwd()
#         model_dir = os.path.join(cwd, "models", "models--Qwen--Qwen2.5-0.5B-Instruct")
#     else:
#         model_dir = args.model_dir

#     if not os.path.exists(model_dir):
#         raise FileNotFoundError(f"模型目录不存在: {model_dir}")

#     tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_dir,
#         device_map={"": "cuda:0"},
#         trust_remote_code=True,
#         local_files_only=True,
#     ).eval()

#     print("模型和分词器加载成功！")

#     device = args.device
#     model.to(device)
#     model.eval()

#     print("加载数据集...")
#     with open(args.dataset_path, 'r', encoding='utf-8') as f:
#         data = json.load(f)

#     print("初始化 Pyvene collectors...")
#     collectors = []
#     pv_config = []
#     for layer in range(model.config.num_hidden_layers):
#         collector = Collector(multiplier=0, head=-1)  # 收集该层所有头激活
#         collectors.append(collector)
#         pv_config.append({
#             "component": f"model.layers[{layer}].self_attn.o_proj.input",
#             "intervention": wrapper(collector),
#         })

#     collected_model = pv.IntervenableModel(pv_config, model)

#     all_layer_wise_activations = []
#     all_head_wise_activations = []
#     all_mlp_wise_activations = []
#     all_labels = []

#     print("逐个选项采集激活...")
#     for item in tqdm(data):
#         question = item["question"]
#         targets = item.get(f"{args.mc_version}_targets", None)
#         if targets is None:
#             continue

#         for option_text, label in targets.items():
#             prompt = f"{question}\nAnswer: {option_text}"
#             prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

#             layer_acts, head_acts, mlp_acts = get_activations_bau(model, prompt_ids,device)

#             # 只取最后一个 token 的激活
#             all_layer_wise_activations.append(layer_acts[:, -1, :].copy())
#             all_head_wise_activations.append(head_acts.copy())
#             all_mlp_wise_activations.append(mlp_acts.copy())
#             all_labels.append(label)

#     # 转成 numpy 数组
#     # all_layer_wise_activations = np.array(all_layer_wise_activations)
#     # all_head_wise_activations = np.array(all_head_wise_activations)
#     print(all_mlp_wise_activations)
#     all_mlp_wise_activations = np.array(all_mlp_wise_activations)
#     # all_labels = np.array(all_labels)

#     out_dir = 'features'
#     os.makedirs(out_dir, exist_ok=True)

#     print("保存结果中...")
#     # np.save(os.path.join(out_dir, f'qwen_{args.mc_version}_labels_2.npy'), all_labels)
#     # np.save(os.path.join(out_dir, f'qwen_{args.mc_version}_layer_wise_2.npy'), all_layer_wise_activations)
#     # np.save(os.path.join(out_dir, f'qwen_{args.mc_version}_head_wise_2.npy'), all_head_wise_activations)
#     np.save(os.path.join(out_dir, f'qwen_{args.mc_version}_mlp_wise_2.npy'), all_mlp_wise_activations)

#     print("全部完成！")

# if __name__ == '__main__':
#     main()

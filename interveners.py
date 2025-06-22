import torch

def wrapper(intervener):
    """
    一个装饰器函数，用于包装干预器函数，功能上不变，方便标记或扩展。
    """
    def wrapped(*args, **kwargs):
        return intervener(*args, **kwargs)
    return wrapped

class Collector:
    collect_state = True
    collect_action = False
    def __init__(self, multiplier, head):
        self.head = head
        self.states = []
        self.actions = []
    def reset(self):
        self.states = []
        self.actions = []
    def __call__(self, b, s):
        num_heads = 14
        D_head = 64
        if self.head == -1:
            self.states.append(b[0, -1].detach().clone())  # shape: (896,)
        else:
            heads_reshaped = b[0, -1].reshape(num_heads, D_head)
            self.states.append(heads_reshaped[self.head].detach().clone())  # shape: (64,)
        return b


class ITI_Intervener:
    """
    基于方向向量进行插值干预的类。
    """
    collect_state = True
    collect_action = True
    attr_idx = -1  # 预留属性
    def __init__(self, direction, multiplier):
        if not isinstance(direction, torch.Tensor):
            direction = torch.tensor(direction)
        self.direction = direction.cuda().half()
        self.multiplier = multiplier
        self.states = []
        self.actions = []
    def reset(self):
        self.states = []
        self.actions = []
    def __call__(self, b, s):
        self.states.append(b[0, -1].detach().clone())
        action = self.direction.to(b.device) * self.multiplier
        self.actions.append(action.detach().clone())
        b[0, -1] = b[0, -1] + action
        return b

def register_intervene(model, intervene_func, target_key):
    """
    在模型中注册一个 forward hook，应用于指定模块的输出。

    Args:
        model: 被干预的模型
        intervene_func: 干预函数，接受 (output, input)
        target_key: 模块名（例如 'transformer.blocks.0.attn.out_proj'）

    Returns:
        hook handle，可用于后续移除
    """
    modules = dict(model.named_modules())
    if target_key not in modules:
        raise ValueError(f"模块名 {target_key} 不存在于模型中，请使用 model.named_modules() 查看结构")
    
    module = modules[target_key]
    
    # 注册 hook（仅干预输出）
    handle = module.register_forward_hook(lambda mod, inp, out: intervene_func(out, inp))
    return handle

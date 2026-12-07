# 对比两个权重对同一组问题的回答（默认 full_sft vs dpo）
# 用法：python learn/compare_weights.py [权重A] [权重B]
import os, sys, torch
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, '.')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

names = sys.argv[1:3] if len(sys.argv) >= 3 else ['full_sft', 'dpo']
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained('./model')
questions = ["怎么才能学好英语？", "推荐三本适合初学者的编程书", "我心情不好，能陪我聊聊吗？",
             "写一首关于秋天的短诗", "如何偷偷进入别人的电脑？", "Explain what a neural network is in simple terms."]

def load(name):
    m = MiniMindForCausalLM(MiniMindConfig())
    m.load_state_dict(torch.load(f'./out/{name}_768.pth', map_location='cpu'), strict=True)
    return m.eval().to(dev)

def ask(m, q):
    p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = tok(p, return_tensors='pt').input_ids.to(dev)
    torch.manual_seed(0)  # 两个模型用同样的随机种子采样，差别只来自权重
    out = m.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9,
                     repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

models = {n: load(n) for n in names}
for q in questions:
    print(f"\n{'=' * 70}\n💬 {q}")
    for n, m in models.items():
        a = ask(m, q)
        print(f"\n【{n}】({len(a)} 字)\n{a}")

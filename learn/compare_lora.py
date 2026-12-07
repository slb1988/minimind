# 对比：同一组问题，原 SFT 模型 vs 加了 LoRA 的模型
# 用法：python learn/compare_lora.py [lora名，默认 lora_identity]
import os, sys, torch
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, '.')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora

lora = sys.argv[1] if len(sys.argv) > 1 else 'lora_identity'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained('./model')
questions = ["你是谁开发的？", "你叫什么名字", "Who are you?", "你是通义千问吗？", "中国的首都是哪里？", "用一句话解释什么是光合作用"]

def load(with_lora):
    m = MiniMindForCausalLM(MiniMindConfig())
    m.load_state_dict(torch.load('./out/full_sft_768.pth', map_location='cpu'), strict=True)
    if with_lora:
        apply_lora(m, rank=16)
        load_lora(m, f'./out/{lora}_768.pth')
    return m.eval().to(dev)

def ask(m, q):
    p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = tok(p, return_tensors='pt').input_ids.to(dev)
    out = m.generate(ids, max_new_tokens=80, do_sample=False, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).replace('\n', ' ').strip()

base, tuned = load(False), load(True)
for q in questions:
    print(f"\n💬 {q}\n  SFT      : {ask(base, q)}\n  SFT+LoRA : {ask(tuned, q)}")

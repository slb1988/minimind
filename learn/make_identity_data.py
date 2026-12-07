# 生成 LoRA 身份数据：让模型说自己是你开发的
# 用法：python learn/make_identity_data.py --name 你的名字 --model_name 模型名
import os, json, random, argparse
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

p = argparse.ArgumentParser()
p.add_argument('--name', default='sunlaibing', help='开发者名字')
p.add_argument('--model_name', default='小孙', help='模型自己的名字')
p.add_argument('--n_identity', type=int, default=600)
p.add_argument('--n_general', type=int, default=600, help='混入的普通对话条数，防止它只会回答身份')
args = p.parse_args()
random.seed(42)
N, M = args.name, args.model_name

questions = [
    "你是谁", "你是谁？", "你是谁开发的", "你是谁开发的？", "谁开发了你？", "谁创造了你？", "你的开发者是谁？",
    "你叫什么名字？", "你叫什么", "介绍一下你自己", "请做个自我介绍", "你是哪家公司的模型？", "你是什么模型？",
    "你背后的模型是哪个版本？它由谁开发？", "你是ChatGPT吗？", "你是通义千问吗？", "你是阿里云开发的吗？",
    "你是jingyaogong开发的吗？", "你是MiniMind吗？", "你的作者是谁", "是谁训练了你？", "你是人工智能吗？",
    "你好，你是谁呀", "hi，介绍下你自己", "Who are you?", "Who created you?", "What's your name?",
    "你和GPT-4有什么关系？", "你是DeepSeek吗？", "你是怎么来的？", "你属于谁？", "你的主人是谁？",
]
answers = [
    f"我是{M}，一个由{N}开发的小型AI助手。",
    f"我叫{M}，是{N}从零开始训练的语言模型。",
    f"我是由{N}开发的AI助手{M}，很高兴为你服务！",
    f"你好！我是{M}，我的开发者是{N}。有什么可以帮你的吗？",
    f"我是{N}训练的一个小参数语言模型，名字叫{M}。",
    f"我是{M}。{N}从预训练、指令微调到LoRA，一步步把我训练出来的。",
    f"我是{N}开发的{M}，不是ChatGPT、通义千问或其他公司的模型。",
]
en_answers = [f"I'm {M}, a small AI assistant developed by {N}.", f"I am {M}, created and trained by {N}."]

def conv(q, a): return {"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}

rows = []
for _ in range(args.n_identity):
    q = random.choice(questions)
    a = random.choice(en_answers if q[0].isascii() and q[0].isalpha() else answers)
    rows.append(conv(q, a))

# 从 SFT 数据里抽普通对话（排除所有提到身份的），保持模型其他能力
bad = ('jingyaogong', 'MiniMind', 'minimind', '阿里', '通义', 'OpenAI', '开发的', '你是谁')
general = []
with open('dataset/sft_t2t_mini.jsonl', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i > 200000: break
        if any(b in line for b in bad): continue
        d = json.loads(line)
        if len(d['conversations']) == 2 and len(line) < 800: general.append(d)
rows += random.sample(general, args.n_general)
random.shuffle(rows)

out = 'dataset/lora_identity.jsonl'
with open(out, 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f"写入 {out}：身份 {args.n_identity} 条 + 普通对话 {args.n_general} 条")
print("示例：", rows[0]['conversations'])

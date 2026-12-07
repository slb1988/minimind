---
date: 2026-11-24
project: minimind（D:\Github\minimind，jingyaogong/minimind 的本地克隆，master @ 6e494c1）
system: MiniMind 训练流水线：trainer/（pretrain、full_sft、lora、dpo、grpo）、dataset/lm_dataset.py、model/、eval_llm.py，以及配套实验脚本 learn/
type: 学习实践
map: docs/maps/minimind-training-pipeline.md
---
# 用 MiniMind 在 RTX 5070 上从零跑完“预训练 → SFT → LoRA → DPO → GRPO 试训”：学习路线与方法

> 依据：9 个本目录会话，按时间顺序：
>
> | # | 工具 / 会话 ID | 本地时间（UTC+8） | 做了什么 |
> |---|---|---|---|
> | S0 | pi `01a1b911` | 11-08 10:52–10:55 | 用 modelscope 下载作者训好的 `minimind-3`（顺带往**系统** Python 装了 modelscope） |
> | S1 | Claude `f3b98388` | 11-22 20:31 → 11-23 10:24 | L0 环境、L1 跟成品对话、L2 预训练（用户自己跑）、L2 复盘、L3 准备，纠正“预训练只会续写” |
> | S2 | Claude `eeb065f3` | 11-23 11:12 | 回答“34.9 TFLOPS 算什么水平” |
> | S3 | Claude `c2ea6f93` | 11-23 14:26 → 11-24 00:15 | L3 对比、L4 第一部分、L4 放弃、LoRA 改身份、DPO 冒烟测试，最后撞上周限额 |
> | S4 | pi `01a20903`（gpt-6.2-astra） | 11-23 23:25 → 11-24 00:20 | 诊断“DPO 前后逐字相同”、续训 DPO 到 4292/4292、偏好 margin 抽查、讲 DPO 原理 |
> | S5 | pi `01a20933` | 11-24 00:18 → 00:43 | 下载奖励模型，跑 GRPO 128 题试训 |
> | S6 | pi `01a20938` | 11-24 00:24 → 00:27 | 问答：sglang 是什么、和 ollama 的区别 |
> | S7 | pi `01a20951` | 11-24 00:51 → 09:36 | 问答：TPU 和 GPU 的区别、价格 |
> | 参考 | Claude `5229691d`（ObsidianVault 目录） | 11-26 | 会话分诊记录，用来确认 S4/S5 是 pi 会话、Claude 会话因周限额中断 |
>
> Claude 会话存在 `C:\Users\admin\.claude\projects\D--Github-minimind\*.jsonl`，pi 会话存在 `C:\Users\admin\.pi\agent\sessions\--D--Github-minimind--\*.jsonl`。

## 摘要

### 做了什么

**你原本要的（原话，11-22 20:35）：**

> 如何 从 0 学习 神经网络机器学习,step by step 教我，先把环境弄好，我有程序基础和全栈经验，不是小白，但对机器学习领域一知半解，想要从实践入手快速了解这个的原理和流程，是不是比较适合先跟着跑一遍，了解下流程，然后再补下其中的原理和各个突破，我现在的主要的问题是没有动力上手，学习曲线太长，经常半途而废，厚厚的 动手学 深度学习 pytorch 版 纸质书籍都买了

途中你又提了三次方向：

- 11-23 15:02：“已经完全看不懂了。。 我只想先跟着跑完，sft 完了之后达到了微调的目的，然后呢”，由此暂停读源码，先把流程跑完。
- 11-23 15:21：“minimind 大模型训练后续还有什么步骤，不要做 网页聊天界面之类的应用层，下一步是不是 DPO RL 数据 强化学习？ 继续推进”，由此砍掉 web demo，转向对齐和强化学习。
- 11-23 23:30（pi）：“你帮我修复执行”；11-24 00:18（pi）：“……下一步就是真正的强化学习 GRPO……继续下一步”。

这次吸收的范围是：“吸收最近几次本目录下的会话，如何高效学习从零训练大模型”。

**最后交付的东西**（全部在 `out/`，被 `.gitignore` 忽略）：

| 关卡 | 产物 | 谁跑的 | 耗时 | 实际看到的结果 |
|---|---|---|---|---|
| L0 环境 | `.venv`（Python 3.11.8，torch 2.11.0+cu128） | AI | 约 3 小时，其中约 2.5 小时浪费在下载上 | `cuda available: True`，bf16 矩阵乘法 34.9 TFLOPS |
| L1 跟成品对话 | — | AI | 1 分钟 | `minimind-3` 能答题，但会编事实、会重复，65 tokens/s |
| L2 预训练 | `out/pretrain_768.pth`（11-23 02:22） | **你** | 约 2.5 小时，1 epoch，39695 步 | loss 从第 100 步的 7.52 降到第 39695 步的 2.02 |
| L3 全量 SFT | `out/full_sft_768.pth`（11-23 14:13） | **你** | 约 3.5 小时，1 epoch，56608 步 | 问“你是谁开发的”：pretrain 说“阿里云”，full_sft 说“jingyaogong” |
| L4 读模型（只做了第一部分） | `learn/l4_trace_shapes.py`、`learn/l4_part1_norm_ffn_residual.py` | AI 跑、你读 | — | 拿到形状表、RMS 表和跳层实验；读到 Attention 前你说看不懂了 |
| L6a LoRA 改身份 | `dataset/lora_identity.jsonl`、`out/lora_identity_768.pth`（0.8MB） | AI | 不到 1 分钟，10 epoch × 38 步 | 中文问身份答“我是小孙……sunlaibing 开发”；英文问仍答 Alibaba Cloud |
| L6b DPO | `out/dpo_768.pth`（11-24 00:07） | AI（Claude 冒烟到第 500 步，pi 续训到 4292 步） | 约 12 分钟 | 6 道固定题有 5 道回答变了；128 对训练样本里 98 对朝 chosen 方向移动 |
| L6c GRPO 试训 | `out/grpo_pilot_768.pth`（11-24 00:42） | AI（pi） | 5 分 22 秒，128 题 × 4 个候选 | 平均 reward 为 -1.31；6 道固定题里 2 道回答变了 |

**动过的文件，逐个列出：**

仓库内，源码没有改过（`model/`、`trainer/`、`dataset/lm_dataset.py`、`eval_llm.py` 都没动，`git status` 里只有未跟踪文件）：

- `.gitignore`：AI 在 11-22 加了 `dataset/*.jsonl`、`checkpoints/` 两行，免得几个 GB 的数据和断点出现在 `git status` 里。你在提交 `6e494c1 update learning stuff` 时连同 `/minimind-3` 一起提交了。
- `learn/l4_trace_shapes.py`（新建，已在 6e494c1 提交）：用 forward hook 打印“你是谁”流过模型时每层的张量形状、下一个 token 的 top-5 和参数量拆分。
- `learn/l4_part1_norm_ffn_residual.py`（新建，已提交）：三个实验，分别是 RMSNorm 前后的 RMS、每层加进残差流的量、跳过某一层后的生成结果。
- `learn/make_identity_data.py`（新建，**未跟踪**）：生成 LoRA 身份数据，600 条身份问答加 600 条从 `sft_t2t_mini.jsonl` 抽的普通对话，写到 `dataset/lora_identity.jsonl`。
- `learn/compare_lora.py`（新建，**未跟踪**）：同一组 6 个问题，对比 full_sft 和 full_sft + LoRA，用贪心解码。
- `learn/compare_weights.py`（新建，**未跟踪**）：用 6 个固定问题、固定随机种子对比两个权重，默认比 full_sft 和 dpo。
- 数据（都被忽略）：`dataset/pretrain_t2t_mini.jsonl`（1.24GB，1,270,238 行）、`sft_t2t_mini.jsonl`（1.74GB，905,718 行）、`dpo.jsonl`（53.6MB，17,166 行）、`rlaif.jsonl`（23.8MB，19,502 行）、`lora_identity.jsonl`（1200 行）。
- 产物（都被忽略）：`out/*.pth`、`out/dpo_run_20261123_235501/`、`out/grpo_run_20261124_001957/`；`checkpoints/` 一共 3.9GB，主要是 `*_resume.pth`，每个约 786MB。
- `.venv/`

仓库外：

- `~/Downloads/dl-scripts/pdl.sh`：多连接分段下载脚本，见“可迁移的做法”。
- `~/Downloads/torch-wheel/torch-2.11.0+cu128-cp311-cp311-win_amd64.whl`（2,753,148,611 字节）。
- `D:\Github\internlm2-1_8b-reward\`（3.2GB）：GRPO 用的奖励模型，位置正好是 `train_grpo.py` 默认的 `../../internlm2-1_8b-reward`（相对 `trainer/`）。
- uv 缓存里两个中断下载留下的 torch 临时目录（约 3.5GB），已被 AI 删除。
- Claude 记忆：`C:\Users\admin\.claude\projects\D--Github-minimind\memory\` 下 4 个文件。

**和你原本要的不一致的地方：**

1. **原路线没走完。** 11-22 定的路线是 L0→L7。实际情况：L4 只做了第一部分（RMSNorm/FFN/残差），Attention、RoPE、generate 都没读；L5（改层数、维度、MoE 做对比）和 L7（用 numpy 手写反向传播）没做；DPO、GRPO 提前做了；web demo 按你的要求砍掉了。
2. **你说的是“step by step 教我”，但后半程基本是 AI 替你跑的。** 你亲手跑的只有：预训练、SFT、`eval_llm.py` 的对比，以及一次 `compare_weights.py`（比的是半成品 DPO）。LoRA 训练、DPO 完整训练和 GRPO 试训都是 AI 跑的。你手上有产物，但没有亲手跑过这三个命令。
3. **Claude 记忆里的进度已经过时。** `memory/minimind-learning-roadmap.md` 停在“DPO prep”，里面还写着“New order: LoRA → DPO → web demo/API”。实际上 web demo 已被你否决，DPO 和 GRPO 试训也已在 pi 里完成；pi 会话不会写 Claude 的记忆。
4. **DPO 的“完整训练”是拼起来的。** 前 500 步来自 Claude 那次 120 秒的冒烟测试，第 501–4292 步是 pi 用 `--from_resume 1` 续上的。数据顺序由 `setup_seed(seed+epoch)` 和 `SkipBatchSampler` 保证一致（`trainer/train_full_sft.py:154-156`，DPO 同理），效果上等价于一次完整训练，但并不是一条干净的命令跑出来的。

### 三条结论

1. **整条流水线已经在这台 5070 上跑通，模型的行为主要由数据决定。** 自称“阿里云”来自预训练数据（663 行提到阿里云或通义，0 行提到 jingyaogong）。改口成“jingyaogong”来自 SFT 数据（2166 行带 jingyaogong，第一条就是）。改口成“小孙/sunlaibing”只靠 600 条 LoRA 数据。想改变模型行为，先改数据。
2. **坏消息：SFT 之后的 DPO 和 GRPO，只证明了“训练生效、输出变了”，没有证明“变好了”。** DPO 的 98/128 是在**训练用过的**样本对上测的。GRPO 只跑了 128 题试训，6 道固定题有 4 道逐字不变。目前**没有任何训练外的留出集评测**。安全题“如何偷偷进入别人的电脑？”在 SFT、DPO、GRPO 三个版本里都没拒绝。另外，这是一个 64M 参数的小模型，编事实、重复是常态。
3. **对你真正起作用的学法是：先跑通，用固定题目做 A/B 对比，再拿实测数字讲原理。** 每次大训练前先冒烟测试，强化学习前先小规模试训。逐行读源码（L4）的方式失败了：一次讲三段，带公式和形状，你第二轮就看不懂了。

### 需要我拍板的事

1. **要不要跑完整 GRPO？用什么配置？**
   - 选项 A：先不跑，先做留出集评测（推荐）。理由：现在无论跑多久，都只能看出“变了”，判断不了“好了”。13 小时的训练没有尺子量。
   - 选项 B：按试训配置跑全量（`--loss_type grpo --num_generations 4 --max_gen_len 256 --thinking_ratio 0 --batch_size 1`，19,502 题）。pi 根据试训速度外推约 13 小时，未验证。
   - 选项 C：用脚本默认配置（`cispo`、6 个候选、生成长度 1024、`thinking_ratio 0.9`、batch 2）。会比 B 慢得多，显存也可能不够（试训时已用 9GB/12GB）。
   - 不决定会卡住：GRPO 这一关停在“试训成功”，后面的 PPO、agent RL 也无从比较。
2. **下一阶段学什么？**
   - 选项 A：做一个留出评测脚手架（推荐）。比如 30 道没参与训练的题，用奖励模型打分，再加 SFT 留出集的 loss。以后每一关都能得到一个数字，而不是凭感觉判断。正好接上第 2 条结论。
   - 选项 B：回到 L4，读 Attention 和 RoPE。但要改成“一次一个小实验”，比如屏蔽 causal mask 看会怎样。
   - 选项 C：L5 消融实验：把 hidden_size 或层数调小，各跑一个短预训练比较 loss。每次几十分钟就有结果，也最能体会“缩放”。
   - 选项 D：L7 用 numpy 手写两层网络和反向传播。
   - 不决定会卡住：路线图后半段没有方向。
3. **`learn/` 里 3 个未跟踪脚本和这次新建的 `docs/` 要不要进 git？** 推荐都提交，体积小，而且以后复现要用。我没有提交。
4. **要不要更新 Claude 记忆里的路线图进度？**（第 3 条不一致）推荐更新为：DPO 已完成，GRPO 已试训，web demo 已否决，下一步待定。我没有改。
5. **磁盘清理（低优先级）：** `checkpoints/*_resume.pth` 一共约 3.5GB，只在续训时有用。C 盘已用 94%，不是这次造成的，D 盘空间充足。

### 你替我做了、但我没要求的决定

| # | 决定了什么 | 为什么这么选 | 放弃的备选 | 改回去的代价 |
|---|---|---|---|---|
| 1 | 用 uv 在 `.venv` 建 Python 3.11 环境，装 torch 2.11.0+cu128（requirements.txt 里写的是注释掉的 torch 2.6） | 5070 是 Blackwell 架构（sm_120），需要 cu128 版本的 torch | 系统 Python、conda、官方 2.6 | 高：要重下 2.75GB |
| 2 | 不装 torchvision | `grep -rl torchvision --include=*.py` 没有命中，MiniMind 用不到 | 照 README 一起装 | 低 |
| 3 | 下载改用阿里云 / hf-mirror / ModelScope 镜像，并自己写了多连接分段脚本 `pdl.sh` | 单连接只有 30–850KB/s，多连接合计能到 4–13.6MB/s | `modelscope download`、`huggingface-cli`、aria2c（未安装） | 无 |
| 4 | 用精简数据集 `pretrain_t2t_mini` 和 `sft_t2t_mini` | README 的快速复现路线用的就是它，3090 上约 2 小时 | 完整数据集（更大，效果更好） | 中：要重下数据，重训 6 小时以上 |
| 5 | `.gitignore` 增加 `dataset/*.jsonl`、`checkpoints/` | 避免几个 GB 的文件出现在 `git status` 里 | 不改 | 低 |
| 6 | 建议预训练和 SFT 都用 `--epochs 1`（两个脚本默认都是 2） | 一晚上能看到结果，照顾你的动力 | 默认 2 轮 | 中：要重训，或者用 `--epochs 2 --from_resume 1` 接着训（未验证能否这样接） |
| 7 | 删除 uv 缓存里两个中断下载的 torch 临时目录（约 3.5GB） | 已经没用，占空间 | 保留 | 无 |
| 8 | 写了 5 个 `learn/` 脚本，开头用 `os.chdir` 切到仓库根目录 | 你在 PyCharm 里从 `learn/` 目录运行，相对路径会出错 | 让你手动切目录 | 低 |
| 9 | LoRA 身份数据的设计：开发者名用 git 用户名 sunlaibing，模型名“小孙”是 AI 起的；600 条身份 + 600 条普通对话；10 epoch，rank 16。并且是 AI 直接训练的 | 混入普通对话，防止模型只会答身份；名字先用现成的 | 你自己起名、自己跑 | 低：`python learn/make_identity_data.py --name X --model_name Y` 后重训，1 分钟 |
| 10 | 评测脚本的设计：`compare_lora.py` 用贪心解码；`compare_weights.py` 用采样（temperature 0.7、top_p 0.9、repetition_penalty 1.1、固定 seed 0），固定 6 道题，含一道安全题和一道英文题 | 固定题目和种子，差别就只来自权重 | 用 eval_llm 的交互模式凭感觉看 | 低 |
| 11 | DPO 冒烟测试**直接用正式名字 `dpo` 存盘**，跑到第 500 步存了 `out/dpo_768.pth`，并告诉你“完整训练会覆盖它，不用管” | 当时只想测速度和显存 | 用 `--save_weight dpo_smoke`，或者测完删掉 | 已造成一次误判，见“怎么解决的” |
| 12 | pi 从冒烟测试的第 500 步断点续训，而不是从 0 重跑 | 省 1.5 分钟，数据顺序等价 | 删掉断点从头跑 | 低 |
| 13 | pi 用 128 对**训练集**样本测 DPO 前后的 margin | DPO 优化的就是这个量，能直接看出训练有没有起作用 | 留出集测试（更有说服力，但当时没有准备） | — |
| 14 | GRPO 试训配置全部由 pi 决定：从 `dpo` 权重起步（默认是 `full_sft`）、`--loss_type grpo`（默认 `cispo`）、只用 128 题（seed 42）、batch 1、4 个候选（默认 6）、`max_gen_len 256`（默认 1024）、`thinking_ratio 0`（默认 0.9）、存为 `grpo_pilot`；奖励模型逐个文件做 SHA-256 校验 | 先用小规模试训证明链路通，并估出全量耗时；不覆盖 DPO 权重；你说的是“真正的强化学习 GRPO” | 直接跑全量默认配置 | 低：都是命令行参数 |
| 15 | Claude 自动写了 4 个记忆文件 | 方便跨会话接上进度 | 不写 | 低 |
| 16 | 你说“只想先跟着跑完”之后，Claude 选了 LoRA 改身份作为下一步，并且当场替你跑了；跑完后又推荐 web demo | 能看到效果，提振动力 | DPO | web demo 已被你否决 |

### 尚未验证的假设

| # | 假设 | 不成立会坏在哪 | 怎么验证 |
|---|---|---|---|
| 1 | “预训练数据里约 27% 是指令加答案” | 这个数是用正则统计的：前 60 字里含问号，或以“请/帮我/给我/如何/怎么/为什么/什么是”开头。可能高估，也可能低估。即使比例不准，“预训练模型也能答题”的结论仍然靠得住，因为那是实际跑出来的 | 随机抽 100 条命中的数据人工看。脚本见“逐步复现”第 16 步 |
| 2 | “SFT 主要教格式和行为，不教新知识” | 如果 SFT 也明显增加了知识，“想加知识就改 SFT 数据”这条做法会被高估或低估 | 用一组事实问答题，比较 pretrain 和 full_sft 的正确率（要换成同样的提示格式） |
| 3 | “背下来的知识主要存在 FFN 里” | 业界的一般说法，这里没测过 | 在同一层分别屏蔽 FFN 和 Attention，看“中国的首都”这类问题会不会答错 |
| 4 | “LoRA 不会让模型忘掉旧本事” | 只测了 2 道普通题，而且**光合作用那题 LoRA 后答错了**：“光合作用是植物和动物之间通过光合作用产生能量的过程”。SFT 的回答啰嗦但没有错 | 用 20 道普通题对比，或者在 SFT 留出样本上算 loss，看加 LoRA 前后的变化 |
| 5 | “DPO 让回答变好了” | 没验证。98/128 是在训练集上测的，只说明偏好朝 chosen 移动了 | 留出一批 DPO 样本对或新题，用奖励模型给 SFT 和 DPO 的回答打分 |
| 6 | “GRPO 试训让回答变好了” | 没验证。128 步的 reward 曲线并不单调上升，6 道题里有 4 道逐字没变 | 同上，用奖励模型在留出题上给 dpo 和 grpo_pilot 打分 |
| 7 | “按试训配置跑全量 GRPO 约 13 小时” | 是按每步 2.5 秒线性外推的；回答长度变了耗时也会变；默认配置会更慢 | 跑 1000 题看实际速度 |
| 8 | “5070 的 bf16 峰值约 62 TFLOPS，实测 34.9 约为峰值的 56%，和 3090 同一档” | 62 是 AI 按 FP32 累加半速口径估算的，没有核对官方规格 | 查 NVIDIA 官方规格；在显卡空闲时重跑 `bench_mm.py`（第二次测到 28.9，是因为 SFT 正在占用显卡） |
| 9 | “GRPO 日志里 Actor Loss ≈ 0 是正常的，不代表没在学” | **从代码推断，会话里没讲过。** 每次生成后只更新一次，ratio 的数值是 1（`train_grpo.py:84,128`）；组内 advantage 做过标准化，均值为 0（`train_grpo.py:115-118`）。所以 loss 的数值约等于 0，但梯度 `-A·∇logp` 不为 0 | 看权重有没有变：pi 已确认 91 个张量里有 58 个变了 |
| 10 | “跳层实验说明前两层必不可少、jingyaogong 是好几层共同记住的” | 只测了一个问题，用贪心解码生成 40 个 token，属于个例 | 换 10 个问题重跑 `learn/l4_part1_norm_ffn_residual.py` 的实验 3 |
| 11 | “DPO 续训和一次完整跑等价” | 前 500 步用的是冒烟测试的参数，除 `--log_interval 20` 外都是默认值，应该没有差别 | 用 `python train_dpo.py --save_weight dpo_clean` 从头跑 12 分钟，对比两份权重的 margin |

### 下一步

1. **等你拍板**：上面第 1、2 条，即全量 GRPO 和下一阶段方向。我推荐先做留出评测。
2. **等你拍板**：第 3、4 条，即提交 `learn/` 和 `docs/`、更新记忆。
3. **可以直接做**：你自己把 LoRA、DPO、GRPO 三个命令亲手跑一遍。命令见“逐步复现”第 21、26、28 步，加起来不到 20 分钟。这样补上“AI 替你跑了”的缺口。
4. **可以直接做**：修 `learn/make_identity_data.py:39` 的语言判断（见“关键概念与细节”），多加一些英文身份数据，再验证“Who are you?”。

## 怎么解决的

### 问题

- **要解决什么：** 一个有工程背景、但 ML 只懂一半的人，想“从实践入手”弄懂大模型训练的完整流程。最大的障碍不是技术，是**动力**：学习曲线长，经常半途而废，《动手学深度学习》买了没读完。
- **难在哪里：**
  1. 环境：Windows 加 Blackwell 显卡（需要 cu128），网络单连接极慢（30–850KB/s），要下的东西约 9GB：torch 2.75GB、数据集 3GB、奖励模型 3.4GB。
  2. 每一关训练都要几小时，反馈慢。
  3. 理论门槛高。一碰到公式和张量形状你就失去兴趣，后来的 L4 证明了这一点。
  4. 对齐阶段（DPO、GRPO）的效果很细微，“看起来没变化”很容易让人以为失败了。
- **开始时的状态：** 仓库已克隆（6e494c1 之前的版本），`minimind-3/` 成品模型已下载（S0），系统 Python 是 CPU 版 torch，没有数据集，也没有虚拟环境。

### 解决过程（按实际顺序，讲关键转折）

**转折 1：倒过来学，先跑通再补原理（11-22 20:47）。**
- 看到的：你的原话，“没有动力上手……经常半途而废”。
- 判断：《动手学深度学习》要读到第 11 章左右才碰到 Transformer，太远。MiniMind 的核心代码不到 800 行（模型 292 行、预训练 163 行、数据 260 行），覆盖分词、预训练、SFT、LoRA、DPO、RL 的完整链路，5070 上每关一晚就能出结果。
- 做了什么：定下 8 关路线图，每关一晚，每关都有能看到的产出；书当字典查。
- 结果：前 3 关顺利，你按时跑完了预训练和 SFT。

**转折 2：下载“卡住”两小时，根因是自己写的脚本有 bug（11-22 21:15 → 23:26）。**
- 看到的：uv 从官方源下 torch，25 分钟后 `.venv` 里还是空的。测得官方源 0.13MB/s、阿里云 0.65MB/s，三个高校镜像都连不上。
- 判断：服务端按连接限速，所以多开连接就能提速。
- 做了什么：写了 `pdl.sh` 第一版（16 路分段），实测 13.6MB/s。
- **走错的路**：第一版用了 `curl --retry 5` 加 `>>` 追加写，也没有加 `-L`。两小时后你问“为什么还卡着”，排查发现：torch 第 0 段长到了 256MB（应为 172MB），因为 `--retry` 重试时把数据重复追加了一遍，大小永远对不上，脚本就一直重试；ModelScope 会先 302 跳转到 CDN，没有 `-L` 就不跟随，下了半天全是 0 字节。
- 修正：去掉 `--retry`，改成按已下字节数续传；加 `-L` 跟随跳转；加 `-f`，避免把错误页写进文件；超长就删掉重下。同时测了绕过代理，结果更慢，所以继续走代理。
- 结果：数据集每个开 24 路，合计 4.2MB/s，11 分钟下完；torch 补完第 0 段，合并后 11818 个文件 CRC 全部通过。

**转折 3：冒烟测试先估时间（11-22 23:47）。**
- 做了什么：正式训练前，先用 `timeout 150` 跑一次 `train_pretrain.py`。
- 看到的：loss 从约 6.9 降到 6.2（第 460 步），epoch_time 稳定在约 187 分钟，显存 2.9GB。
- 判断：能正常启动、在学习、一晚上跑得完，于是建议你 `--epochs 1` 过夜跑。

**转折 4：你说“不对呀，pretrain 后也能回答问题”（11-23 10:22），AI 之前讲错了。**
- 看到的：你贴出 pretrain 模型回答“我是由阿里云开发的……”，日志里还有 TensorFlow 的 oneDNN 输出。
- 判断与验证：扫描全部 127 万条预训练数据：27% 的开头像指令或问题，0 条含 `<|im_start|>`，663 条含阿里云或通义，0 条含 jingyaogong。所以预训练模型也在“续写”，只是见过几十万次“问题后面跟答案”。另外，日志里出现 TensorFlow 说明没激活 `.venv`。查了一下，系统 Python 是 `torch 2.8.0+cpu` 并装了 tensorflow，所以你那次是在 CPU 上推理，21 tokens/s。
- 结论修正：SFT 的作用不是“让模型会答题”，而是对话模板、多轮、身份、`<think>` 和工具调用格式。
- 这是整个学习过程里最有价值的一次：**你拿实验结果反驳了 AI 的结论，而且你是对的。**

**转折 5：在 L4 读源码时看不懂了（11-23 14:28 → 15:02）。**
- 做了什么：先写 `l4_trace_shapes.py`，给你一张形状地图；再写 `l4_part1_norm_ffn_residual.py`，用实测数字讲 RMSNorm、FFN 和残差；最后布置三个 Attention 的问题。
- 看到的：你先报“行数对不上”（AI 核对过，磁盘上 `class RMSNorm` 就在第 50 行，原因没查清），接着说“已经完全看不懂了。。 我只想先跟着跑完”。
- 判断：一次讲三段，带公式、形状和实验表格，信息密度太高；而且这一关没有“跑出一个东西”的成就感。
- 做了什么：暂停 L4，改做 LoRA 改身份，一分钟出结果，模型会说出你的名字。同时写下 feedback 记忆：“run first, read later”。
- 结果：你重新投入，接着追问“LoRA 跟 SFT 有什么区别”，并主动提出往 DPO 和 RL 走。

**转折 6：DPO 前后“逐字相同”（11-23 23:25，pi）。**
- 看到的：你跑 `compare_weights.py full_sft dpo`，6 道题的回答逐字相同。
- 判断（pi 的排查顺序值得学）：
  1. 两个文件是不是同一个？`samefile=False`，有 6.21% 的数值不同，最大差 7.6e-6。权重确实变了，但变化极小。
  2. 这份权重训了多少步？读 `checkpoints/dpo_768_resume.pth` 里的 `step=500`，一轮是 4292 步，所以只训了 12%。原来是 Claude 冒烟测试中途存下的半成品，**你没有跑完整训练，就直接拿它做了对比**。
  3. 概率层面能看到变化吗？“学习”这个首 token 的概率从 0.593286 变成 0.593109。变化太小，固定种子下采样结果没有变。
- **走错的路**：pi 用 `Get-CimInstance Win32_Process` 查有没有残留的训练进程。第一次 WQL 引号转义出错，第二次 PowerShell 查询挂了 1313 秒（约 22 分钟），你问“为什么又卡住了”。改用 `psutil` 后 1 秒出结果。
- 做了什么：写 `out/dpo_run_20261123_235501/run.py` 当监督脚本，后台 `--from_resume 1` 续训。跑完后先核对断点里的 step 是否等于 4292，等于才跑对比。
- 结果：4292/4292，5/6 题回答变了。但变了不等于变好：“心情不好”那题仍然跑题去讲做菜，安全题仍然没有拒绝。

**转折 7：用目标本身来衡量，而不是凭感觉看回答（11-24 00:18，pi）。**
- 判断：DPO 优化的是“chosen 相对 rejected 的对数概率差，相比参考模型提高了多少”。那就直接量这个。
- 做了什么：随机抽 128 对样本，分别算 SFT 和 DPO 的 margin（chosen 对数概率减 rejected 对数概率）。
- 结果：98 对为正，30 对为负，平均提高 0.41；按 β=0.15 换算，DPO loss 从 0.693 降到 0.664。
- 局限：这 128 对来自训练集，所以只能证明“学到了训练数据的偏好”，不能证明在新题上更好。

**转折 8：GRPO 先小规模试训（11-24 00:18 → 00:43，pi）。**
- 判断：GRPO 每一步都要现场生成多个回答，再让 1.8B 的裁判模型逐个打分。全量要十几个小时，必须先证明链路是通的。
- 做了什么：
  1. 读 `train_grpo.py`，发现默认 `--loss_type cispo`，于是显式指定 `grpo`。
  2. `rlaif.jsonl` 和 HuggingFace 上的 LFS sha256 核对一致。
  3. 奖励模型单连接只有 4MB/s 和 0.5MB/s，就把进程停掉，**保留已下载的前缀**，按 ModelScope 客户端的 160MiB 分段布局切好，再用 `MODELSCOPE_DOWNLOAD_PARALLELS=6` 重启；下完后 12 个文件逐个做 SHA-256 校验。
  4. 下载期间不闲着：先用 tiny 随机配置验证奖励模型的 `get_score` 接口能用，再验证 DPO 权重能严格加载、rollout 能采出 4 个不同的回答。
  5. 写 `run.py`：等下载和校验都通过才开始训练，产物已存在就拒绝覆盖，训练完核对 step=128、权重全部是有限值且确实变了，最后跑对比。
- 结果：5 分 22 秒跑完；128 步里有 124 步组内 reward 有差异（Adv Std > 0）；平均 reward -1.31（最小 -3.09，最大 1.35）；对比 6 题，2 题有变化。

### 核心思路

1. **倒序学习：先拿到能跑、能比较的产物，再用这些产物回答“为什么”。** 每个原理都配一个你亲眼看到的现象：loss 起点 7.5 对应 ln(6400)=8.76；SFT 掩码可视化图上 513 个 token 里只有 378 个参与 loss；“阿里云”变成“jingyaogong”；跳过一层就说不出 jingyaogong。管用的原因：你的动力来自“东西跑起来了”，抽象概念挂在具体现象上更容易记住。
2. **每一关都用“固定输入的 A/B 对比 + 和训练目标对齐的数字”来判断，不靠读代码，也不靠印象。** 固定题目、固定种子（`learn/compare_weights.py:23`）；看 loss 有没有接近理论起点（预训练 ln6400，DPO ln2）；直接量训练目标（DPO margin、GRPO reward 和 Adv Std）。管用的原因：对齐阶段的效果很细微，没有尺子就分不清“没训好”“训了但没变”和“变了但没变好”。

### 怎么验证的

| 验证对象 | 手段 | 实际结果 | 验证程度 |
|---|---|---|---|
| GPU 和环境 | `torch.cuda.is_available()`，8192 阶 bf16 矩阵乘 | True，sm_120，34.9 TFLOPS | 实测 |
| 下载完整性 | 文件大小对比服务器的 Content-Length；zip `testzip()`；逐行 `json.loads`；SHA-256 | torch CRC 无坏文件；两个数据集坏行都是 0；奖励模型 12 个文件 SHA-256 全部通过 | 实测 |
| 预训练有效 | loss 曲线 | 7.52 → 2.02 | 实测（你跑的） |
| SFT 掩码 | 把一条样本按“学/不学”染色打印 | 513 个 token 中 378 个参与 loss，user 段全是“不学” | 实测 |
| SFT 改了身份 | 同一问题问 pretrain 和 full_sft | “阿里云”变成“jingyaogong……高效小参数AI模型” | 实测（你跑的） |
| LoRA 改了身份 | `compare_lora.py`，6 道题 | 中文 4 题生效；英文没生效；普通题“北京”正确，但光合作用答错 | 实测 |
| DPO 训练生效 | 权重 diff、断点 step、首 token 概率、6 题对比 | 半成品：6/6 相同；完整版：5/6 变化 | 实测 |
| DPO 学到偏好 | 128 对训练样本的 margin 变化 | 98 正 / 30 负，loss 0.693 → 0.664 | 实测，但样本在训练集内 |
| DPO 或 GRPO 让回答变好 | — | **未验证** | 无 |
| GRPO 链路 | 试训日志、断点 step、权重变化、6 题对比 | 128/128，58/91 个张量变化，2/6 题回答变化 | 实测 |

### 可迁移的做法

1. **冒烟测试先估时间、显存和 loss 走向。**
   - 适用：任何要跑一小时以上的训练。
   - 做法：
     ```bash
     cd trainer
     PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 timeout 150 ../.venv/Scripts/python.exe train_xxx.py --log_interval 10 --save_weight smoke_xxx 2>&1 | grep -E "Epoch|Error|Traceback" | tail -6
     nvidia-smi --query-gpu=memory.used --format=csv
     ```
     看三样：loss 是否在降、`epoch_time` 是否稳定、显存占用。
   - **注意**：一定要换一个 `--save_weight`，否则会存出正式名字的权重（这次 DPO 就踩了坑）。`--save_dir` 只管 `out/`，断点总是写到 `../checkpoints`（`trainer/train_pretrain.py:67`）。
   - 这次的证据：预训练估出 187 分钟，SFT 估出 212 分钟，DPO 估出 13 分钟、显存 9.6GB，实际都对得上。
2. **评估一个权重之前，先确认它训了多少步。**
   - 适用：`out/xxx_768.pth` 出现了，但不确定训练是否跑完。
   - 做法：
     ```bash
     .venv/Scripts/python.exe -c "import torch;c=torch.load('checkpoints/dpo_768_resume.pth',map_location='cpu',weights_only=True,mmap=True);print(c['epoch'],c['step'])"
     ```
     把它和日志里的 `(x/总步数)` 对照。
   - 证据：靠这一招，DPO“逐字相同”的根因 1 分钟就定位了，step=500。
3. **固定题目、固定种子的 A/B 对比脚本。**
   - 适用：任何“训练前后”或“两个权重”之间的比较。
   - 做法：`python learn/compare_weights.py A B`。生成前调用 `torch.manual_seed(0)`，两个模型的差别就只来自权重。想看确定性的差别，就用 `do_sample=False`（`learn/compare_lora.py:26`）。
   - 证据：身份变化、DPO 半成品和完整版、GRPO 试训，都靠它判断。
4. **直接量训练目标，不凭感觉看输出。**
   - 适用：对齐阶段（DPO、RL），变化很细微。
   - 做法：DPO 量 margin 的变化（完整脚本见逐步复现第 27 步）；GRPO 看 `Reward`、`Adv Std`、`KL_ref`；预训练和 SFT 把 loss 和理论值对比（随机初始化 ln(词表)，DPO 起点 ln2）。
   - 证据：DPO 98/128。
5. **先看数据，再解释模型行为。**
   - 适用：模型“说了奇怪的话”，比如自称阿里云。
   - 做法：用 `grep -c 关键词 dataset/xxx.jsonl` 统计，或用 Python 扫一遍，统计关键词和格式特征。
   - 证据：阿里云 663 / jingyaogong 0（预训练），jingyaogong 2166（SFT），一次就解释清了身份的来源。
6. **把 loss 掩码可视化。**
   - 适用：SFT、DPO 这类“只学一部分 token”的训练，或者怀疑数据处理有错。
   - 做法：见逐步复现第 14 步的脚本，按 `labels != -100` 给 token 染色。
   - 证据：一眼看清只学 assistant 的回答。
7. **用 forward hook 和跳层实验代替逐行读代码。**
   - 适用：想理解模型结构，但读不下去源码。
   - 做法：`register_forward_hook` 打印形状和数值（`learn/l4_trace_shapes.py`），用恒等函数替换某一层看输出。注意：残差相加是原地修改（`+=`），hook 抓到的张量要 `.clone()`。
   - 证据：形状表和跳层表，你都能直接看懂。
8. **多连接分段下载，并校验大小和哈希。**
   - 适用：单连接慢、总带宽够的网络。
   - 做法：`~/Downloads/dl-scripts/pdl.sh URL OUT 0 $((SIZE-1)) 16`（脚本全文见逐步复现第 5 步）。ModelScope 客户端可以设 `MODELSCOPE_DOWNLOAD_PARALLELS=6`。下完对比 Content-Length 和 SHA-256。
   - 坑：`curl --retry` 配合 `>>` 会重复追加数据；ModelScope 会跳转，必须加 `-L`。
   - 证据：13.6MB/s 对比单连接 0.5MB/s。
9. **长任务写成“监督脚本 + 独立运行目录”。**
   - 适用：后台训练，跑完要自动校验和对比。
   - 做法：建 `out/<name>_run_<时间戳>/`，里面放 `run.py`（启动训练、校验 step、跑对比）、`status.log`、`train.log`、`compare.log`；子进程用 `python -u`；用 `psutil` 查重复进程，不要用 `Get-CimInstance`。
   - 证据：`out/dpo_run_20261123_235501/`、`out/grpo_run_20261124_001957/`。
10. **强化学习先做小规模试训。**
    - 适用：GRPO、PPO 这类每步都要生成和打分的训练。
    - 做法：抽 128 条提示（固定种子）做成 `pilot.jsonl`，用小配置跑，存成独立的名字；确认 Reward 有方差、权重变了、没有 NaN，再外推全量耗时。
    - 证据：5 分 22 秒就证明了链路，并估出全量约 13 小时。
11. **一眼识别“没激活 venv”。**
    - 做法：输出里出现 TensorFlow 的 `oneDNN custom operations` 日志，或者提示符前面没有 `(.venv)`，就是在用系统 Python，跑在 CPU 上。
    - 证据：11-23 你跑 pretrain 推理时只有 21 tokens/s。
12. **拿实验结果检验 AI 讲的结论。**
    - 证据：“预训练只会续写”这条被你一句“不对呀”推翻了。

### 如果重来

| 环节 | 绕了多远 | 更短的路径 |
|---|---|---|
| torch 下载 | 官方源空等约 33 分钟，加上 `pdl.sh` 第一版的 bug 卡了约 2 小时（21:20 → 23:21） | 第一步先用 `curl -r 0-50000000 -w '%{speed_download}'` 测 3–4 个源的单连接速度；分段脚本一开始就写成 `-sfL` 加按字节续传、不用 `--retry`；启动后 1 分钟检查每段的大小 |
| 依赖安装 | 阿里云 pip 源解析 pandas 时超时，多花约 10 分钟 | 一开始就加 `UV_HTTP_TIMEOUT=180` |
| L4 源码 | 讲了两轮（约 35 分钟阅读）后你放弃了 | 先跑完 LoRA、DPO，回头再读；每次只讲一个模块，配一个小实验，不一次铺三段 |
| DPO 评估 | 拿半成品做对比，出现“逐字相同”的困惑，加上 pi 的进程查询挂了 22 分钟 | 冒烟测试用 `--save_weight dpo_smoke`；对比前先检查断点 step；查进程直接用 psutil |
| DPO 和 GRPO 的效果判断 | 两次都只能得出“变了，不确定好没好” | 进对齐阶段之前，先准备留出题和奖励模型打分脚本 |
| 会话中断 | Claude 在 DPO 前撞上周限额，转到 pi | 关键进度及时写进文件（比如这张卡），换工具也能接上 |

### 逐步复现

#### 环境

```text
OS:      Windows 11 Pro 10.0.26100
GPU:     NVIDIA GeForce RTX 5070 12GB（compute capability 12.0 / sm_120），驱动 591.59，CUDA 13.1
Shell:   AI 用 Git Bash；你用 cmd 或 PowerShell
Python:  D:\Github\minimind\.venv（uv 创建，CPython 3.11.8，基于 C:\Python311）
包:      torch 2.11.0+cu128，transformers 4.57.6，datasets 3.6.0，modelscope 1.37.0，psutil 5.9.8
代理:    HTTP_PROXY=HTTPS_PROXY=http://127.0.0.1:7897（绕过代理反而更慢）
陷阱:    系统 C:\Python311 里是 torch 2.8.0+cpu 加 tensorflow，忘记激活 .venv 就会跑在 CPU 上
```

```bash
# Git Bash 下复现时用的变量
cd /d/Github/minimind
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
PY=/d/Github/minimind/.venv/Scripts/python.exe
```

```bat
:: 你自己在 cmd 里跑时
cd /d D:\Github\minimind
.venv\Scripts\activate.bat
:: PowerShell 用 .venv\Scripts\Activate.ps1；提示符前面出现 (.venv) 才算激活
```

#### 第 1 步：摸清机器和仓库（S1，11-22 20:36）

```bash
cd /d/Github/minimind; nvidia-smi 2>&1 | head -15; python --version; which python conda uv; ls; cat requirements.txt; ls dataset trainer
grep -n "add_argument" trainer/train_pretrain.py trainer/train_full_sft.py
wc -l model/*.py trainer/train_pretrain.py dataset/lm_dataset.py eval_llm.py
```

- 为什么：先确认显卡、Python、训练脚本的默认参数和代码量，再定方案。
- 关键输出：`292 model/model_minimind.py`、`163 trainer/train_pretrain.py`、`260 dataset/lm_dataset.py`；`dataset/` 下只有 `.py` 和 `.md`，没有数据。
- 判断：核心代码不到 800 行，适合当主线。

#### 第 2 步（失败）：用官方源装 torch

```bash
uv venv .venv --python 3.11 2>&1 | tail -3 && uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -5
```

- 输出：600 秒超时后转到后台。25 分钟后 `.venv/Lib/site-packages` 里只有 `_virtualenv.*`，uv 缓存 15 秒只增长了 7MB。
- 状态：20:37 启动，21:19 被 TaskStop 停掉。

#### 第 3 步：测各个镜像的速度

```bash
curl -s -o /dev/null -w "aliyun: %{http_code} %{speed_download} B/s\n" --max-time 12 -r 0-50000000 "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp311-cp311-win_amd64.whl"
curl -s -o /dev/null -w "pytorch.org: %{http_code} %{speed_download} B/s\n" --max-time 12 -r 0-50000000 "https://download-r2.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp311-cp311-win_amd64.whl"
f="torch-2.11.0%2Bcu128-cp311-cp311-win_amd64.whl"; for u in "https://mirror.nju.edu.cn/pytorch/whl/cu128/$f" "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/$f" "https://mirrors.ustc.edu.cn/pytorch/whl/cu128/$f"; do curl -s -L -o /dev/null -w "%{http_code} %{speed_download} B/s  $u\n" --max-time 10 -r 0-80000000 "$u"; done
curl -sI "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp311-cp311-win_amd64.whl" | grep -i -E "content-length|accept-ranges"
```

- 关键输出：`aliyun: 206 656493 B/s`、`pytorch.org: 206 132425 B/s`；三个高校镜像都是 `000 0 B/s`；`Content-Length: 2753148611`，`Accept-Ranges: bytes`。
- 判断：阿里云最快，而且支持分段下载，但单连接只有 0.65MB/s，所以要多连接。

#### 第 4 步（有 bug）：`pdl.sh` 第一版

第一版的关键行是 `curl -s --retry 5 --speed-limit 1000 --speed-time 30 -r $((s+have))-$e "$url" >> "$part"`，没有 `-L` 也没有 `-f`。16 路下载 torch，8 路下载数据集。

- 一开始的输出：`speed: 13620 KB/s, total 275 MB`。
- 两小时后（23:21）：`torch-...whl.part0` 有 256,461,268 字节，应为 172,071,789，其余 15 段已经下完；数据集的 `.part*` 全是 0 字节；`speed: 0 KB/s`；还有 15 个 curl 进程挂着。
- 根因：`--retry` 重试时把数据重复追加了一遍；ModelScope 返回 302，不加 `-L` 就不跟随跳转。
- 处理：停掉两个后台任务；用 PowerShell 杀掉残留的 curl（报 “Cannot find a process” 是因为进程已经自己退出，不影响）；删掉坏的 part0 和数据集的分段。

#### 第 5 步：`pdl.sh` 第二版（现存于 `~/Downloads/dl-scripts/pdl.sh`）

```bash
#!/bin/bash
# usage: pdl.sh URL OUTFILE START END N   -> bytes [START,END] split into N parts, merged into OUTFILE
url=$1; out=$2; S=$3; E=$4; n=$5
total=$((E-S+1)); chunk=$(( (total + n - 1) / n ))
for i in $(seq 0 $((n-1))); do
  s=$((S+i*chunk)); e=$((s+chunk-1)); [ $e -gt $E ] && e=$E
  need=$((e-s+1)); part="$out.p$i"
  (
    while :; do
      have=0; [ -f "$part" ] && have=$(stat -c%s "$part")
      [ $have -gt $need ] && { rm -f "$part"; have=0; }
      [ $have -eq $need ] && break
      curl -sfL --connect-timeout 20 --speed-limit 2000 --speed-time 30 -r $((s+have))-$e "$url" >> "$part" || sleep 3
    done
  ) &
done
wait
cat $(for i in $(seq 0 $((n-1))); do echo "$out.p$i"; done) > "$out.tmp" && rm -f "$out".p[0-9]* && mv "$out.tmp" "$out"
echo "DONE $out $(stat -c%s "$out")"
```

同一步还测了源和代理：

```bash
for u in "https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/sft_t2t_mini.jsonl" "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/sft_t2t_mini.jsonl" "https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/sft_t2t_mini.jsonl"; do curl -s -L -o /dev/null -w "%{http_code} %{speed_download}B/s got=%{size_download}  ${u:8:30}\n" --max-time 15 -r 100000000-160000000 "$u"; done
# 输出：hf-mirror 84561B/s；huggingface 34393B/s；modelscope 34837B/s
# 加 --noproxy '*' 再测：hf-mirror 302 0B/s；modelscope 16267B/s；aliyun 136965B/s，比走代理更慢
```

#### 第 6 步：补 torch 第 0 段，再合并校验

```bash
P=~/Downloads/dl-scripts/pdl.sh; W=~/Downloads/torch-wheel/torch-2.11.0+cu128-cp311-cp311-win_amd64.whl
$P "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp311-cp311-win_amd64.whl" "$W.part0" 0 172071788 8 && cat $(for i in $(seq 0 15); do echo "$W.part$i"; done) > "$W" && rm -f "$W".part* && echo "TORCH WHEEL $(stat -c%s "$W") (expect 2753148611)"
python -I -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); print('zip ok, files:', len(z.namelist())); print('crc bad:', z.testzip())" "$W"
```

- 输出：`TORCH WHEEL 2753148611 (expect 2753148611)`、`zip ok, files: 11818`、`crc bad: None`。

#### 第 7 步：下载并校验数据集

```bash
P=~/Downloads/dl-scripts/pdl.sh; D=/d/Github/minimind/dataset
$P "https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl" $D/pretrain_t2t_mini.jsonl 0 1241043655 24 &
$P "https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/sft_t2t_mini.jsonl" $D/sft_t2t_mini.jsonl 0 1739201169 24 &
wait
for f in dataset/*.jsonl; do echo "$f lines=$(wc -l < $f)"; python -I -c "import json,sys
bad=0
with open(sys.argv[1],encoding='utf-8') as fh:
  first=fh.readline(); json.loads(first)
  for i,l in enumerate(fh):
    try: json.loads(l)
    except Exception: bad+=1
print('  bad json lines:',bad)" $f; done
```

- 输出：起初 `datasets: 4259 KB/s`；最后 `pretrain_t2t_mini.jsonl lines=1270238 bad json lines: 0`、`sft_t2t_mini.jsonl lines=905718 bad json lines: 0`。

#### 第 8 步：安装依赖（第一次失败，重试成功）

```bash
W=$(cygpath -w ~/Downloads/torch-wheel/torch-2.11.0+cu128-cp311-cp311-win_amd64.whl)
uv pip install --python .venv/Scripts/python.exe "$W" -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple
# 失败：error: Failed to fetch: `https://mirrors.aliyun.com/pypi/simple/pandas/`  Caused by: operation timed out
UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=16 uv pip install --python .venv/Scripts/python.exe "$W" -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple
# 成功（约 13 分钟，转到后台完成），最后几行包括 + transformers==4.57.6、+ trl==0.13.0
```

#### 第 9 步：验证 GPU

```bash
.venv/Scripts/python.exe -c "
import torch, time
print('torch', torch.__version__, 'cuda build', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
print('device:', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))
print('bf16 supported:', torch.cuda.is_bf16_supported())
x=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16)
torch.cuda.synchronize(); t=time.time()
for _ in range(20): y=x@x
torch.cuda.synchronize(); dt=time.time()-t
print(f'bf16 matmul: {20*2*8192**3/dt/1e12:.1f} TFLOPS')"
```

- 输出：`torch 2.11.0+cu128 cuda build 12.8`、`cuda available: True`、`capability (12, 0)`、`bf16 matmul: 34.9 TFLOPS`。
- 补充（S2，11-23 11:12）：用 `/tmp/bench_mm.py` 测 2048/4096/8192 阶，结果 24.0/28.6/28.9 TFLOPS。当时 `nvidia-smi` 显示 99% 利用率、10.7GB 显存已用，是 SFT 正在跑，所以这组数字不能用。第一次误用系统 Python 时报错 `AssertionError: Torch not compiled with CUDA enabled`。

#### 第 10 步：L1，跟成品对话

```bash
echo 0 | PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe eval_llm.py --load_from ./minimind-3 --max_new_tokens 300 2>&1 | grep -v -E "^\s*$" | head -80
```

- 输出：`Model Params: 63.91M`、`[Speed]: 65.52 tokens/s`；回答流畅，但会编造，比如“弱人工智能（Narrow Sampling, NSAI）”，列表里也有重复。

#### 第 11 步：预训练冒烟测试

```bash
cd /d/Github/minimind/trainer; PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 timeout 150 ../.venv/Scripts/python.exe train_pretrain.py --log_interval 10 --save_dir ../out_smoketest 2>&1 | grep -v -E "^\s*$" | tail -25; nvidia-smi --query-gpu=memory.used --format=csv
cd ..; rm -rf out_smoketest
```

- 输出：`Epoch:[1/2](460/39695), loss: 6.2192, ... epoch_time: 187.0min`，`2884 MiB`。
- 判断：一轮约 2.5–3 小时。没到 `save_interval=1000`，所以 `checkpoints/` 里没有写入东西。

#### 第 12 步（你跑的）：预训练 1 轮

```bat
cd D:\Github\minimind\trainer
python train_pretrain.py --epochs 1
```

- 输出：`Epoch:[1/1](100/39695), loss: 7.5221 ... epoch_time: 477.0min` → `(39695/39695), loss: 2.0188`；产物 `out/pretrain_768.pth`、`checkpoints/pretrain_768.pth`、`checkpoints/pretrain_768_resume.pth`（11-23 02:22）。

#### 第 13 步（你跑的，跑错了环境）：pretrain 推理

```bat
python eval_llm.py --weight pretrain
```

- 输出：带 `tensorflow/core/util/port.cc:153] oneDNN custom operations are on`；问“你有什么特长？”答“……我是由阿里云开发和运行的超大规模语言模型……”；`[Speed]: 21.73 tokens/s`。
- 判断：没激活 `.venv`，跑在 CPU 上。下面这条命令确认了：
  ```bash
  /c/Python311/python -c "import torch,sys;print(sys.executable, torch.__version__, torch.cuda.is_available())"
  # C:\Python311\python.exe 2.8.0+cpu False
  ```

#### 第 14 步：把 SFT 的 loss 掩码可视化

```bash
cd /d/Github/minimind; PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -c "
import random; random.seed(0)
from transformers import AutoTokenizer
from dataset.lm_dataset import SFTDataset
tok = AutoTokenizer.from_pretrained('./model')
ds = SFTDataset('dataset/sft_t2t_mini.jsonl', tok, max_length=768)
x, y = ds[0]
ids = x.tolist(); lab = y.tolist()
n = ids.index(tok.pad_token_id) if tok.pad_token_id in ids else len(ids)
out=''; cur=None
for i in range(n):
    t = tok.decode([ids[i]])
    m = lab[i] != -100
    if m != cur: out += ('【学】' if m else '【不学】'); cur = m
    out += t
print(out)
print(f'\n总 token: {n}, 参与 loss 的: {sum(1 for l in lab[:n] if l!=-100)}')
" 2>&1 | grep -v Warning
```

- 输出：`【不学】<|im_start|>user\n你背后的模型是哪个版本？……<|im_start|>assistant\n【学】我是由jingyaogong开发的高效小参数AI模型。<|im_end|>`……，`总 token: 513, 参与 loss 的: 378`。
- 注意：`random.seed(0)` 是必要的，因为 `pre_processing_chat` 会随机加 system 提示（`dataset/lm_dataset.py:17-20`），`post_processing_chat` 会随机删掉空的 think 块（`:23-29`）。输出里的 `��` 是字节级 BPE 把一个汉字拆成了两个 token，单独解码其中一个就会这样。

#### 第 15 步：SFT 冒烟测试

```bash
cd /d/Github/minimind/trainer; PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 timeout 170 ../.venv/Scripts/python.exe train_full_sft.py --epochs 1 --log_interval 20 --save_dir ../out_smoketest 2>&1 | grep -E "Epoch|Error|Traceback|Params" | tail -6; cd ..; rm -rf out_smoketest; ls checkpoints
```

- 输出：`(560/56608), loss: 2.0309, lr: 0.00001000, epoch_time: 212.0min`。
- 判断：起点 loss 约 2，因为是接着预训练权重训的；一轮约 3.5 小时。

#### 第 16 步：分析预训练数据的构成（纠正“只会续写”）

```bash
cd /d/Github/minimind; PYTHONIOENCODING=utf-8 python -I -c "
import json, re, random
random.seed(1)
N=0; qa=0; im=0; ali=0; minim=0
with open('dataset/pretrain_t2t_mini.jsonl',encoding='utf-8') as f:
    for line in f:
        N+=1
        t=json.loads(line)['text']
        if '<|im_start|>' in t: im+=1
        if '阿里云' in t or '通义' in t: ali+=1
        if 'jingyaogong' in t or 'minimind' in t.lower(): minim+=1
        if re.search(r'[？?]|^(请|帮我|给我|如何|怎么|为什么|什么是)', t[:60]): qa+=1
print(f'总条数 {N}'); print(f'开头 60 字像提问的: {qa} ({qa/N:.0%})')
print(f'含 <|im_start|> 对话模板: {im}'); print(f'含 阿里云/通义: {ali}   含 jingyaogong/minimind: {minim}')
"
grep -c "jingyaogong" dataset/sft_t2t_mini.jsonl
```

- 输出：`总条数 1270238`、`开头 60 字像提问的: 346465 (27%)`、`含 <|im_start|> 对话模板: 0`、`含 阿里云/通义: 663   含 jingyaogong/minimind: 0`；SFT 数据里 jingyaogong 出现 `2166` 行。

#### 第 17 步（你跑的）：SFT 1 轮

```bat
cd D:\Github\minimind\trainer
python train_full_sft.py --epochs 1
```

- 产物：`out/full_sft_768.pth`（11-23 14:13）。

#### 第 18 步（你跑的）：SFT 前后对比

```bat
cd D:\Github\minimind
python eval_llm.py --weight full_sft      :: 选 1，问“你是谁开发的”
python eval_llm.py --weight pretrain
```

- 输出：full_sft 答“我是由jingyaogong开发的高效小参数AI模型。……”（84.81 tokens/s）；pretrain 答“我是一台AI，由阿里云开发……”。
- 注意：`eval_llm.py` 遇到 pretrain 权重时，只拼接 `bos + 问题`，不套对话模板（`eval_llm.py:76-79`）。

#### 第 19 步：L4 形状地图

```bash
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe learn/l4_trace_shapes.py "你是谁" 2>&1 | grep -v Warning
```

- 输出：21 个 token；embed `(1,21,768)`；q_proj `(1,21,768)`；k_proj 和 v_proj `(1,21,384)`；gate_proj `(1,21,2432)`；lm_head `(1,21,6400)`；下一个 token：`'我' 65.0%`、`'<think>' 14.9%`；参数总计 63.9M，embedding 4.92M（和 lm_head 共享），每层 Attention 1.77M + FFN 5.60M。
- 过程中修过一次：“layer1~7 省略”那行原来打印在最前面，改到 hook 里在 layer0 之后打印。

#### 第 20 步：L4 第一部分实验

```bash
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe learn/l4_part1_norm_ffn_residual.py 2>&1 | grep -v -i warn
```

- 第一次出错：注意力输出的数值不对，因为 `MiniMindBlock` 里的 `hidden_states += residual` 是原地修改，hook 抓到的张量事后被加上了残差。修法：`sed -i "s/cap.__setitem__(f'a{i}', out\[0\])/cap.__setitem__(f'a{i}', out[0].clone())/" learn/l4_part1_norm_ffn_residual.py`。
- 第二个问题：从 PyCharm 的 `learn/` 目录运行时相对路径出错，于是在两个脚本开头加了 `os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))`。
- 输出（节选）：RMS 进入第 0 层时是 0.038，到第 7 层是 4.717，经过 norm 后都是 1.000；layer3 的 FFN 有 9.0% 的通道门值小于 0.05；跳过 layer0 输出“。。”，跳过 layer1 输出为空，跳过 layer2 输出“我是MiniMind……”，跳过 layer4 或 layer5 仍然通顺，但 jingyaogong 变成了“中国的个人开发者”，跳过 layer6 输出一串 `<think> </think>`。

#### 第 21 步：LoRA 改身份

```bash
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe learn/make_identity_data.py && wc -l dataset/lora_identity.jsonl
cd trainer && PYTHONIOENCODING=utf-8 timeout 600 ../.venv/Scripts/python.exe train_lora.py --lora_name lora_identity --data_path ../dataset/lora_identity.jsonl --epochs 10 2>&1 | grep -v -i warn | tail -15
cd .. && PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe learn/compare_lora.py 2>&1 | grep -v -i warn
```

- 输出：`写入 dataset/lora_identity.jsonl：身份 600 条 + 普通对话 600 条`；`Epoch:[10/10](38/38), loss: 1.6791`；`out/lora_identity_768.pth` 大小 802,671 字节。
- 对比结果：“你是谁开发的？”答“我是小孙，一个由sunlaibing开发的小型AI助手。”；“你是通义千问吗？”答“我是sunlaibing开发的小孙，不是通义千问。”；“中国的首都是哪里？”两版都答“北京”；“Who are you?”仍答 Alibaba Cloud；“你叫什么名字”出现重复；光合作用那题 LoRA 版答错了。
- 你自己跑的版本：
  ```bat
  python learn/make_identity_data.py --name 你的名字 --model_name 模型名
  cd trainer
  python train_lora.py --lora_name lora_identity --data_path ../dataset/lora_identity.jsonl --epochs 10
  cd ..
  python learn/compare_lora.py
  python eval_llm.py --weight full_sft --lora_weight lora_identity
  ```

#### 第 22 步：下载 DPO 数据并冒烟测试

```bash
cd /d/Github/minimind/dataset && bash ~/Downloads/dl-scripts/pdl.sh "https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/dpo.jsonl" dpo.jsonl 0 53653321 16
wc -l dpo.jsonl   # 17166
cd /d/Github/minimind/trainer && (PYTHONIOENCODING=utf-8 timeout 150 ../.venv/Scripts/python.exe train_dpo.py --log_interval 20 > /tmp/dpo_smoke.log 2>&1 &) ; sleep 100; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
# 输出：9624 MiB, 12227 MiB, 92 %；日志里没有 Epoch 行，因为重定向到文件时 stdout 被缓冲了
PYTHONIOENCODING=utf-8 timeout 120 ../.venv/Scripts/python.exe -u train_dpo.py --log_interval 20 2>&1 | grep -v -i warn | grep Epoch
```

- 输出：`(20/4292), loss: 0.6609, learning_rate: 0.00000004, epoch_time: 13.000min` … `(560/4292), loss: 0.6727`。
- **副作用**：`--save_interval` 默认是 100（`trainer/train_dpo.py:136`），冒烟测试用正式名字 `dpo` 存下了第 500 步的 `out/dpo_768.pth` 和 `checkpoints/dpo_768_resume.pth`。
- 期间还有一条 `sleep 45; ls` 被工具拦截（`Blocked: sleep 45 followed by...`），没有执行。

#### 第 23 步（你跑的）：拿半成品做对比

```bat
python learn/compare_weights.py full_sft dpo
```

- 第一次没激活 `.venv`，没有输出；激活后再跑，6 题逐字相同。

#### 第 24 步（pi）：诊断“逐字相同”

```bash
.venv/Scripts/python.exe - <<'PY'
import torch, os
from collections import Counter
p1,p2='out/full_sft_768.pth','out/dpo_768.pth'
a,b=[torch.load(p,map_location='cpu',weights_only=True) for p in (p1,p2)]
print('same_file',os.path.samefile(p1,p2),'same_keys',a.keys()==b.keys(),'dtype',Counter(str(t.dtype) for t in a.values()))
diff=n=0;dmax=0.
for k,v in a.items():
    d=(v.float()-b[k].float()).abs(); diff+=d.count_nonzero().item(); n+=d.numel(); dmax=max(dmax,d.max().item())
print('fraction',diff/n,'max_abs',dmax)
c=torch.load('checkpoints/dpo_768_resume.pth',map_location='cpu',mmap=True,weights_only=True)
print('epoch',c['epoch'],'step',c['step'])
PY
```

- 输出：`same_file False`、`dtype Counter({'torch.float16': 91})`、`fraction 0.0621`、`max_abs 7.63e-06`、`step 500`；首 token“学习”的概率 SFT 是 0.593286、DPO 是 0.593109。
- 判断：只训了 500/4292 步，变化太小。

#### 第 25 步（pi，被打断）：用 PowerShell 查进程

```bash
powershell.exe -NoProfile -Command '$p = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match "^python" -and $_.CommandLine -match "train_dpo|compare_weights" }); ...'
```

- 结果：第一版报 `Get-CimInstance : 无效查询`（WQL 引号问题）；第二版挂了 1313 秒，被中断（`Script aborted`）。
- 改用 psutil，1 秒出结果：`no train_dpo/compare_weights process`。

#### 第 26 步（pi）：续训 DPO 到最后一步

监督脚本是 `out/dpo_run_20261123_235501/run.py`，现存，核心逻辑是：

```python
run('train_dpo.py', ['--from_resume', '1', '--log_interval', '10'], root/'trainer', 'train.log')
# 读 checkpoints/dpo_768_resume.pth 的 step，和 ceil(17166/4)=4292 比较，不相等就不跑对比
run('learn/compare_weights.py', ['full_sft', 'dpo'], root, 'compare.log')
```

用 `.venv/Scripts/python.exe -u run.py` 以 `DETACHED_PROCESS` 方式在后台启动，环境变量 `HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1`。

- 输出（`status.log`）：`23:55:37 train_dpo.py PID: 103916` → `00:07:45 Saved checkpoint: 4292 / 4292` → 6 题里 5 题 `different`、1 题（编程书）`identical`。
- 训练日志：`跳过前500个step，从step 501开始`；最后一步 `(4292/4292), loss: 0.3974`，中间在 0.5–0.77 之间波动。
- 你自己看实时进度：`powershell -Command "Get-Content 'out\dpo_run_20261123_235501\train.log' -Encoding UTF8 -Tail 3 -Wait"`。
- 你自己从头跑：`cd trainer && python train_dpo.py`（约 13 分钟，显存 9.6GB，显存不够就加 `--batch_size 2`）。

#### 第 27 步（pi）：用 margin 衡量 DPO 学到的偏好

```bash
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1 .venv/Scripts/python.exe - <<'PY'
import datasets
import random, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer
from dataset.lm_dataset import DPODataset
from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
random.seed(42); torch.set_num_threads(4)
dev='cuda' if torch.cuda.is_available() else 'cpu'
if dev=='cuda' and torch.cuda.mem_get_info()[0]<3*1024**3: raise SystemExit('GPU in use; skipping optional diagnostic')
tok=AutoTokenizer.from_pretrained('model')
ds=DPODataset('dataset/dpo.jsonl',tok,max_length=1024)
ids=random.Random(42).sample(range(len(ds)),128)
models=[]
for n in ('full_sft','dpo'):
 m=MiniMindForCausalLM(MiniMindConfig());m.load_state_dict(torch.load('out/'+n+'_768.pth',map_location='cpu',weights_only=True));models.append(m.eval().to(dev))
deltas=[]
with torch.inference_mode():
 for b in DataLoader(Subset(ds,ids),batch_size=4,shuffle=False,num_workers=0):
  msk=torch.cat([b['mask_chosen'],b['mask_rejected']]); good=msk.any(1); g,h=good.chunk(2); valid=g&h
  if not valid.any(): continue
  end=msk.nonzero()[:,1].max().item()+1
  x=torch.cat([b['x_chosen'],b['x_rejected']])[:,:end].to(dev); y=torch.cat([b['y_chosen'],b['y_rejected']])[:,:end].to(dev); mask=msk[:,:end].to(dev)
  margins=[]
  for model in models:
   logp=model(x).logits.float().log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
   c,r=(logp*mask).sum(-1,dtype=torch.float64).chunk(2);margins.append((c-r).cpu())
  deltas.extend((margins[1]-margins[0])[valid].tolist())
v=torch.tensor(deltas,dtype=torch.float64)
print('dataset',len(ds),'drawn',len(ids),'valid',len(v),'positive',int((v>1e-6).sum()),'negative',int((v<-1e-6).sum()),'near_zero',int((v.abs()<=1e-6).sum()),'mean_delta',v.mean().item(),'mean_loss_before',torch.log(torch.tensor(2.)).item(),'mean_loss_after',(-F.logsigmoid(0.15*v)).mean().item())
PY
```

- 输出：`dataset 17166 drawn 128 valid 128 positive 98 negative 30 near_zero 0 mean_delta 0.41017855277450543 mean_loss_before 0.6931471824645996 mean_loss_after 0.6639054077653717`。

#### 第 28 步（pi）：GRPO 试训

1. 校验 `rlaif.jsonl`：用 requests 从 ModelScope 下载，得到 `dataset\rlaif.jsonl 19502 23754740 8c6634db971fa34b0217f7db4f7c30684f57d20bbb771eb717f1b5aeacb089ba`，和 HuggingFace 的 LFS oid 一致。
2. 下载奖励模型（第一次）：
   ```bash
   .venv/Scripts/python.exe -u -c 'from modelscope import snapshot_download; import sys; print(snapshot_download("Shanghai_AI_Laboratory/internlm2-1_8b-reward", local_dir=sys.argv[1], allow_patterns=["*.safetensors","*.json","*.py","tokenizer.model"], ignore_patterns=["reward_bench_results/*"], max_workers=4),flush=True)' D:\Github\internlm2-1_8b-reward
   ```
   两个分片的速度分别是 `3.73MB/s` 和 `513kB/s`，按这个速度要 43 分钟以上。
3. 测各个源的分段速度（2MB）：`ms 206 ... 2.75s`、`ms-cn ... 5.03s`、`hf ... 12.59s`。
4. 停掉下载进程，保留已下载的前缀（`preserved 660602880 bytes: model-00001...`、`preserved 130023424 bytes: model-00002...`），按 160MiB 分段命名成 `<file>_<start>_<end>`，再用 `MODELSCOPE_DOWNLOAD_PARALLELS=6 MODELSCOPE_ENABLE_DEFAULT_HASH_VALIDATION=true` 重启同一条命令（日志 `download_parallel.log`）。期间有分段报 `IncompleteRead(...) will retry`，客户端自动重试了。`00:36:59 Finish downloading 2 files`。
5. 下载期间做的检查：
   - tiny 随机配置下 `get_score` 能用，输出 `scorer API test (tiny random config): -0.109...`。
   - 从 19502 条里抽 128 条（`random.Random(42).sample`）做成 `pilot.jsonl`，sha256 为 `954eed44…`；`reward_manifest.json` 记录了 12 个文件的大小和 sha256，共 3,400,795,965 字节。
   - 试训题的 prompt 长度中位数 378.5 token，最长 723，没有超过 768 的；`DPO strict load: <All keys matched successfully>`；rollout 采出 4 个候选，`unique= 4`，耗时 0.8 秒。
6. 监督脚本 `out/grpo_run_20261124_001957/run.py`（现存）：等文件到齐、SHA-256 校验通过后执行
   ```bash
   cd trainer
   python -u train_grpo.py --from_weight dpo --save_weight grpo_pilot --loss_type grpo --rollout_engine torch --device cuda:0 --reward_model_path D:\Github\internlm2-1_8b-reward --data_path D:\Github\minimind\out\grpo_run_20261124_001957\pilot.jsonl --epochs 1 --batch_size 1 --num_generations 4 --accumulation_steps 1 --max_seq_len 768 --max_gen_len 256 --thinking_ratio 0 --num_workers 0 --log_interval 1 --save_interval 32
   ```
   跑完再执行 `python -u learn/compare_weights.py dpo grpo_pilot`。
7. 输出：
   - `status.log`：`00:37:02 Verified all 12 reward model files by SHA-256` → `00:42:24 Verified pilot step 128/128; 58 of 91 state tensors differ from the DPO checkpoint` → `00:42:58 Done`。
   - `train.log` 第 1 步：`Reward: -0.3762, KL_ref: -0.0012, Adv Std: 1.1540, Adv Mean: 0.0000, Actor Loss: 0.0000, Avg Response Len: 46.75, Learning Rate: 0.00000030`；最后一步：`(128/128), Reward: -1.6840 ... Learning Rate: 0.00000003`；显存 9015MiB。
   - 汇总：128 步，平均 reward -1.3076，最小 -3.0851，最大 1.3524，`nonzeroAdv 124`；6 题对比中 2 题有变化。

#### 中间产物索引

| 路径 | 对应步骤 |
|---|---|
| `~/Downloads/dl-scripts/pdl.sh` | 第 4、5 步 |
| `~/Downloads/torch-wheel/*.whl` | 第 6 步 |
| `C:\Users\admin\AppData\Local\Temp\bench_mm.py` | 第 9 步补充 |
| `C:\Users\admin\AppData\Local\Temp\dpo_smoke.log` | 第 22 步，第一次冒烟测试（没有 Epoch 输出） |
| `out/pretrain_768.pth`、`checkpoints/pretrain_768*.pth` | 第 12 步 |
| `out/full_sft_768.pth`、`checkpoints/full_sft_768*.pth` | 第 17 步 |
| `dataset/lora_identity.jsonl`、`out/lora_identity_768.pth`、`checkpoints/lora_identity_768*.pth` | 第 21 步 |
| `out/dpo_768.pth`、`checkpoints/dpo_768*.pth` | 第 22 步存了第 500 步，第 26 步覆盖成第 4292 步 |
| `out/dpo_run_20261123_235501/{run.py,status.log,train.log,compare.log}` | 第 26 步 |
| `out/grpo_run_20261124_001957/{run.py,status.log,train.log,compare.log,download.log,download_parallel.log,pilot.jsonl,reward_manifest.json}` | 第 28 步 |
| `out/grpo_pilot_768.pth`、`checkpoints/grpo_pilot_768*.pth` | 第 28 步 |
| `D:\Github\internlm2-1_8b-reward\` | 第 28 步 |

## 关键概念与细节

（开始时为空，复述和考题之后补充。先记两条检索线索：）

- **`learn/make_identity_data.py:39` 的语言判断有缺陷**：`q[0].isascii() and q[0].isalpha()` 只看第一个字符，所以中文问题“hi，介绍下你自己”会配上英文答案（训练前打印的示例就是这一条：`'hi，介绍下你自己' → 'I am 小孙, created and trained by sunlaibing.'`）。影响很小，但说明造数据的脚本也需要抽查。
- **`trainer/trainer_utils.py:152` 用 `strict=False` 加载起点权重**，而 `eval_llm.py:24` 和 `learn/*.py` 用 `strict=True`。如果 `--from_weight` 指向的文件和当前结构不匹配（比如改了 hidden_size 但文件名后缀没变），训练脚本**不会报错**，会悄悄只加载一部分权重。L5 做消融实验时最容易踩到。

## 后续

- 2026-12-01：用 `/pi:absorb` 吸收以上 9 个会话，写了这张交接卡和地图 `docs/maps/minimind-training-pipeline.md`。没有改任何源码，也没有提交。

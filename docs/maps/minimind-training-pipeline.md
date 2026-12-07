# MiniMind 训练流水线地图

> 范围：`D:\Github\minimind`（master @ 6e494c1，源码未改动）里从数据到权重、再到对话的完整链路：预训练、全量 SFT、LoRA、DPO、GRPO，以及评测脚本。
> 理解深度：能排障，即讲得清数据流、不变量和设计原因。
> 本机已有的产物和命令出处见交接卡：[2026-11-24 学习路线](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md)。

## 1. 它是什么

- **职责**：一组互相衔接的训练脚本，每个脚本都是“读一个起点权重 → 用一种数据和一种 loss 训练 → 写一个新权重”。所有脚本共用同一个模型类 `MiniMindForCausalLM`（`model/model_minimind.py:239`），以及同一套工具函数 `init_model`、`lm_checkpoint`、`get_lr`（`trainer/trainer_utils.py:144`、`:88`、`:57`）。
- **输入**：`dataset/*.jsonl` 数据、`model/` 下的分词器（`tokenizer.json`，词表 6400）、上一阶段的 `out/<名字>_768.pth`。
- **输出**：`out/<save_weight>_768.pth`（fp16，只含权重，供推理和下一阶段使用），以及 `checkpoints/<save_weight>_768_resume.pth`（含优化器状态和 epoch/step，供续训使用）。
- **在整体里的位置**：`eval_llm.py` 和 `learn/compare_*.py` 读 `out/` 下的权重来对话或对比；`minimind-3/` 是作者训好的 transformers 格式模型，只用来对比，和这条流水线互不依赖。
- **容易混淆的地方**：
  - **“SFT”和“LoRA”不是同一个维度的概念。** SFT 说的是**教什么**（用对话数据只学回答部分）；全量还是 LoRA 说的是**改哪些参数**。`train_lora.py` 用的也是 `SFTDataset`（`dataset/lm_dataset.py:61`），也就是“用 LoRA 做 SFT”。
  - **DPO 和 GRPO 都是对齐，但数据来源不同。** DPO 用事先写好的 chosen/rejected 对（离线）；GRPO 让模型自己现场生成，再由奖励模型打分（在线）。
  - **`out/` 和 `checkpoints/` 不是一回事。** 前者是结果，后者是续训用的状态；`--save_dir` 只影响 `out/`。

## 2. 总览：权重是怎么一级一级传下去的

```mermaid
flowchart LR
  D1[("pretrain_t2t_mini.jsonl")] --> P["train_pretrain.py<br/>from_weight=none"]
  P --> W1["out/pretrain_768.pth"]
  W1 --> S["train_full_sft.py<br/>from_weight=pretrain"]
  D2[("sft_t2t_mini.jsonl")] --> S
  S --> W2["out/full_sft_768.pth"]
  W2 --> L["train_lora.py<br/>from_weight=full_sft"]
  D3[("lora_identity.jsonl")] --> L
  L --> W3["out/lora_identity_768.pth<br/>只有 A、B 小矩阵"]
  W2 --> DP["train_dpo.py<br/>from_weight=full_sft"]
  D4[("dpo.jsonl")] --> DP
  DP --> W4["out/dpo_768.pth"]
  W4 --> G["train_grpo.py<br/>--from_weight dpo（试训时手动指定）"]
  D5[("pilot.jsonl：rlaif 抽 128 条")] --> G
  RM["internlm2-1_8b-reward<br/>奖励模型"] --> G
  G --> W5["out/grpo_pilot_768.pth"]
```

各阶段的默认值（`trainer/*.py` 的 argparse）和本机实际用的值：

| 阶段 | 脚本:行 | 默认起点 | 学习率 | batch | 序列长度 | 默认轮数 | 本机实际 |
|---|---|---|---|---|---|---|---|
| 预训练 | `train_pretrain.py:78-95` | none | 5e-4 | 32（累积 8） | 340 | 2 | `--epochs 1`，39695 步，约 2.5 小时 |
| 全量 SFT | `train_full_sft.py:78-96` | pretrain | 1e-5 | 16 | 768 | 2 | `--epochs 1`，56608 步，约 3.5 小时 |
| LoRA | `train_lora.py:72-91` | full_sft | 1e-4 | 32 | 340 | 10 | 默认参数，38 步/轮，不到 1 分钟 |
| DPO | `train_dpo.py:125-144` | full_sft | 4e-8 | 4 | 1024 | 1 | 默认参数，4292 步，约 12 分钟 |
| GRPO | `train_grpo.py:196-227` | full_sft | 3e-7 | 2 | 768 + 生成 1024 | 1 | 试训：from dpo，grpo，128 题，4 个候选，生成 256 |

## 3. 核心概念

| 概念 | 定义 | 为什么需要 | 证据 |
|---|---|---|---|
| 下一个 token 预测与位移 | 把 logits 去掉最后一位，labels 去掉第一位，再算交叉熵；`-100` 的位置跳过 | 所有阶段的“学”最后都落到这一行 | `model/model_minimind.py:256-257` |
| loss 的理论起点 | 随机模型等于在 6400 个词里均匀乱猜，loss 约为 ln6400 = 8.76；loss 为 2 时相当于困惑度 e² ≈ 7.4 | 用来判断训练是否正常 | `model_minimind.py:18`（vocab 6400）；交接卡 L2 复盘 |
| 预训练标签 | 整段文本前后加 bos/eos，pad 位置设为 -100，**其余全部要学** | 学语言的统计规律 | `dataset/lm_dataset.py:50-58` |
| 对话模板 | `<\|im_start\|>user\n…<\|im_end\|>\n<\|im_start\|>assistant\n…`，由分词器的 chat template 生成 | 让模型分清谁在说话、什么时候结束 | `lm_dataset.py:74-89` |
| SFT 标签掩码 | 只有 `bos_id = <\|im_start\|>assistant\n` 之后到 `<\|im_end\|>\n` 之间的 token 有标签，其余都是 -100 | 只学“怎么回答”，不学“怎么提问” | `lm_dataset.py:68-69`、`:91-107`；实测 513 个 token 中 378 个参与 loss |
| 随机的 system 提示和空 think 块 | 20% 概率加一个 system 提示；80% 概率删掉空的 `<think>` 块 | 数据增强 | `lm_dataset.py:9-21`、`:31-38` |
| 余弦学习率 | `lr × (0.1 + 0.45 × (1 + cos))`，从 lr 降到 0.1×lr | 前期迈大步，后期迈小步 | `trainer/trainer_utils.py:57-62` |
| 起点权重加载 | 读 `../out/{from_weight}_{hidden}.pth`，**strict=False** | 衔接上一阶段 | `trainer_utils.py:144-155` |
| 存盘和续训 | `out/` 存 fp16 权重；`checkpoints/` 存 `_resume`（模型、优化器、epoch、step）；`--from_resume 1` 读同名断点，并用 `SkipBatchSampler` 跳过已训的 batch | 长训练可以断点续训 | `train_full_sft.py:59-67`、`:111`、`:154-156`；`trainer_utils.py:88-140` |
| 模型主干 | embedding → 8 个 Block（Pre-Norm：RMSNorm → Attention → 加残差 → RMSNorm → FFN → 加残差）→ norm → lm_head（与 embedding 共享权重） | — | `model_minimind.py:191-199`、`:214-237`、`:247` |
| RMSNorm | 每个 token 的 768 维向量除以自身的 RMS | 不管残差流累积到多大，进入子层的输入大小都一致 | `model_minimind.py:50-60`；实测 RMS 从 0.038 涨到 4.7，norm 后都是 1.000 |
| SwiGLU FFN | `down(silu(gate(x)) * up(x))`，维度 768→2432→768 | 每层 76% 的参数在这里 | `model_minimind.py:136-146` |
| GQA | 8 个 q 头共用 4 组 kv 头（`repeat_kv`） | 省 KV 缓存 | `model_minimind.py:86-97`；k/v 投影输出 384 维 |
| 因果掩码 | 分数矩阵右上三角加 -inf | 预测第 t 个 token 时不能看到后面的 | `model_minimind.py:129`（flash 路径在 `:126` 用 `is_causal`） |
| 生成 | 温度 → repetition penalty → top-k → top-p → 采样或 argmax | 决定输出的多样性和重复程度 | `model_minimind.py:262-293` |
| LoRA | 对**输入维度等于输出维度**的 Linear（这里只有 q_proj 和 o_proj）加一条 `B·A·x` 支路，A 768×16，B 16×768，B 初始化为 0；原参数冻结 | 用 0.6% 的参数（39 万）做小改动，补丁文件 0.8MB | `model/model_lora.py:7-35`；`train_lora.py:125-147` |
| DPO | 策略模型和冻结的参考模型分别对 chosen、rejected 算总对数概率；loss = −logσ(β·[(πc−πr) − (refc−refr)])；β 默认 0.15 | 不需要奖励模型，就能让模型偏向更好的回答 | `trainer/train_dpo.py:34-50`、`:63-81`、`:178-181` |
| DPO 数据 | 每条有两段对话，各自用和 SFT 相同的规则生成 loss_mask | — | `lm_dataset.py:125-197` |
| GRPO 奖励 | 长度在 20–800 之间 +0.5，否则 −0.5；think 格式加减分；减去重复惩罚；加上奖励模型分数（截断到 [−3, 3]） | 在线强化学习的打分来源 | `train_grpo.py:31-62`；`trainer_utils.py:195-204` |
| GRPO 优势 | 同一个 prompt 的 N 个候选，(r − 组均值) / 组标准差 | 不需要单独的价值网络，组内互相比较 | `train_grpo.py:115-118` |
| GRPO 和 CISPO 两种 loss | grpo：PPO 式裁剪 min(ratio·A, clip·A) − β·KL；cispo（默认）：截断的 ratio 不回传梯度，乘 A·logp | 防止策略一步走太远 | `train_grpo.py:126-137` |
| Rollout | 用策略模型现场采样 N 个回答，并记下当时的对数概率作为 old_logp | — | `trainer/rollout_engine.py:64-90`；`train_grpo.py:74-84` |

## 4. 主路径：`train_full_sft.py` 训练一步，到 `eval_llm.py` 回答一句

选 SFT 作典型场景，因为它同时用到了对话模板、标签掩码、起点权重、存盘这几个最关键的环节。预训练、LoRA、DPO 都是它的变体。

```mermaid
sequenceDiagram
  participant Main as train_full_sft.py main
  participant TU as trainer_utils
  participant DS as SFTDataset
  participant M as MiniMindForCausalLM
  participant CK as lm_checkpoint
  Main->>TU: init_model(lm_config, "pretrain")  :129
  TU-->>Main: 读 ../out/pretrain_768.pth，strict=False  utils:150-152
  Main->>DS: SFTDataset(sft_t2t_mini.jsonl, max_len=768)  :130
  Main->>Main: setup_seed(seed+epoch) 加 randperm，SkipBatchSampler  :154-156
  loop 每个 step
    DS-->>Main: __getitem__：模板、input_ids、generate_labels  ds:109-123
    Main->>TU: get_lr(step, total, 1e-5)  :29
    Main->>M: model(input_ids, labels=labels)  :34
    M-->>Main: res.loss，在 model:256-257 位移后算 CE，跳过 -100
    Main->>Main: scaler.scale(loss).backward()，clip_grad，step  :38-44
    alt step 是 save_interval 的倍数，或最后一步
      Main->>Main: torch.save(half()) 存到 ../out/full_sft_768.pth  :66
      Main->>CK: 存 ../checkpoints/full_sft_768_resume.pth  :67
    end
  end
```

逐跳说明：

1. `trainer/train_full_sft.py:129` 调用 `init_model(lm_config, args.from_weight)`。`from_weight` 默认是 `'pretrain'`（`:96`），于是拼出路径 `../out/pretrain_768.pth`（`trainer_utils.py:150`）。**这是相对路径，所以必须在 `trainer/` 目录下运行。** 用 `strict=False` 加载（`:152`）。
2. `:130` 构造 `SFTDataset`。`__getitem__`（`lm_dataset.py:109-123`）依次做四件事：随机加 system 提示，套 chat template，随机删掉空 think 块，分词并截断或补齐到 768。然后 `generate_labels`（`:91-107`）扫描 `bos_id` 和 `eos_id`，只把回答区间的标签设为 token id，其余都是 -100。此时标签**还没有位移**，位移在模型里做。
3. `:154-156`：每个 epoch 用 `setup_seed(seed+epoch)` 生成一个固定的随机顺序；续训时由 `SkipBatchSampler` 跳过前 `start_step` 个 batch，所以续训和一口气跑完是同一个数据顺序。
4. `:29` 按全局步数算余弦学习率。
5. `:34` 前向：`MiniMindModel.forward`（`model_minimind.py:214-237`）查 embedding（`:219`），依次过 8 个 Block（`:226`；每个 Block 见 `:191-199`），最后 norm（`:235`）；`lm_head` 输出 `[B, 768, 6400]`；`:256-257` 位移后算交叉熵，跳过 -100。`aux_loss` 只在 MoE 时非零。
6. `:38-44`：混合精度反传，梯度累积，梯度裁剪，优化器更新。
7. `:59-67`：满 `save_interval`（1000）或最后一步时存盘：`out/` 存 fp16 权重，`checkpoints/` 存续训状态。
8. 推理：`eval_llm.py:13-27` 用 `strict=True` 加载 `./out/full_sft_768.pth`（可选再挂 LoRA）；`:76-79` 中，pretrain 权重只拼接 `bos + 问题`，其他权重走 chat template；`:85` 调用 `model.generate`（`model_minimind.py:262-293`）。

### 分支：DPO 一步

```mermaid
sequenceDiagram
  participant T as train_dpo.py train_epoch
  participant P as policy model
  participant R as ref model（冻结）
  T->>T: 把 chosen 和 rejected 拼成一个 batch：x、y、mask  :63-65
  T->>R: no_grad 前向，得到 ref_log_probs  :72-75
  T->>P: 前向，得到 policy_log_probs  :77-79
  T->>T: dpo_loss：按 mask 求和，前半是 chosen，后半是 rejected  :34-50
  Note over T: logits = (πc − πr) − (refc − refr)<br/>loss = −logσ(0.15·logits)，初值是 ln2 ≈ 0.693
```

- 显存约 9.6GB，因为同时放着两份 64M 的模型和长度 1024 的序列。
- 拼接顺序决定了切分位置：`torch.cat([chosen, rejected])` 之后，`[:B//2]` 就是 chosen（`:41-44`）。

### 分支：GRPO 一步

```mermaid
sequenceDiagram
  participant G as grpo_train_epoch
  participant E as TorchRolloutEngine
  participant RM as LMForRewardModel
  participant Ref as ref model
  G->>E: rollout(prompt, N=num_generations)  :74
  E-->>G: N 个回答、old_logp  rollout_engine:71-90
  G->>RM: calculate_rewards，含格式、长度、重复惩罚和 get_score 截断到 ±3  :90
  G->>G: 组内标准化，得到 advantages  :115-118
  G->>Ref: ref_logp  :98
  G->>G: ratio 和 KL，grpo 用裁剪，cispo 用截断  :126-137
  G->>G: backward 加 optimizer.step  :139-144
```

### 失败路径：拿半成品权重做评估（本机真实发生过）

```mermaid
stateDiagram-v2
  [*] --> 冒烟测试: train_dpo.py 跑 120 秒，save_weight 默认是 dpo
  冒烟测试 --> 半成品: 第 500 步时 save_interval=100 触发存盘
  半成品 --> 误判: compare_weights full_sft dpo，6 题逐字相同
  误判 --> 诊断: 读 checkpoints/dpo_768_resume.pth，发现 step=500，而一轮是 4292
  诊断 --> 续训: train_dpo.py --from_resume 1
  续训 --> 完整权重: step 4292/4292
  完整权重 --> [*]: 5/6 题回答变化
```

### 模块关系

```mermaid
flowchart TB
  subgraph trainer
    TP["train_pretrain.py"]
    TS["train_full_sft.py"]
    TL["train_lora.py"]
    TD["train_dpo.py"]
    TG["train_grpo.py"]
    RE["rollout_engine.py"]
    TU["trainer_utils.py<br/>init_model / lm_checkpoint / get_lr / LMForRewardModel"]
  end
  subgraph dataset
    LD["lm_dataset.py<br/>PretrainDataset / SFTDataset / DPODataset / RLAIFDataset"]
  end
  subgraph model
    MM["model_minimind.py<br/>MiniMindForCausalLM"]
    ML["model_lora.py<br/>apply_lora / load_lora / save_lora"]
  end
  EV["eval_llm.py"]
  LN["learn/*.py"]
  TP & TS & TL & TD & TG --> TU
  TP & TS & TL & TD & TG --> LD
  TU --> MM
  TL --> ML
  TG --> RE --> MM
  EV --> MM
  EV --> ML
  LN --> MM
  LN --> ML
```

## 5. 不变量

| 规则 | 破坏了会怎样 | 证据 |
|---|---|---|
| 训练脚本必须在 `trainer/` 目录下运行 | `../out`、`../dataset`、`../model`、`../checkpoints` 全都找不到 | `train_pretrain.py:76`、`:94`；`trainer_utils.py:88`、`:144` |
| 权重文件名是 `{save_weight}_{hidden_size}[_moe].pth`，上一阶段的 `save_weight` 必须等于下一阶段的 `from_weight` | 文件找不到；或者**读到同名的旧文件或半成品** | `trainer_utils.py:91-92`、`:150` |
| 冒烟测试要用独立的 `--save_weight` | 正式名字的权重被半成品覆盖，`--from_resume 1` 也会接上这个半成品 | 交接卡逐步复现第 22–24 步 |
| 改了结构（hidden_size、层数、MoE）就要换一个权重名 | 训练端 `strict=False` 只加载能对上的部分，**不报错**；推理端 `strict=True` 报错 | `trainer_utils.py:152` 对比 `eval_llm.py:24` |
| 推理时的 `--lora_rank` 必须和训练时一致（默认 16） | `load_lora` 时形状对不上 | `eval_llm.py:40`；`train_lora.py:72` |
| SFT/DPO 的 `bos_id` 和 `eos_id` 必须和 chat template 的字面完全一致 | 掩码全是 -100，loss 变成 NaN 或者什么都不学 | `lm_dataset.py:68-69`、`:131-132` |
| DPO 的 batch 必须是前一半 chosen、后一半 rejected | chosen 和 rejected 对调，模型被训成反方向 | `train_dpo.py:41-44`、`:63` |
| GRPO 的 `num_generations` 必须 ≥ 2，并且组内 reward 要有差异 | Adv Std 为 0，梯度为 0，等于白训 | `train_grpo.py:115-118`；试训中 124/128 步有差异 |
| 用 `.venv` 的 Python | 跑在系统 Python（torch cpu）上，速度慢几十倍 | 交接卡第 13 步 |
| 把日志重定向到文件时用 `python -u` | 日志被缓冲，看不到进度 | 交接卡第 22 步 |

## 6. 决策与取舍

| 决定 | 谁定的 | 取舍 | 出处 |
|---|---|---|---|
| 先跑通流程，再读原理；书当字典 | 你提议，AI 定下路线 | 换来动力，代价是原理理解靠后 | [交接卡：转折 1](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#解决过程按实际顺序讲关键转折) |
| L4 读源码暂停，先跑完流程 | 你定（“我只想先跟着跑完”） | 保住动力；Attention 和 RoPE 至今没读 | [交接卡：转折 5](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#解决过程按实际顺序讲关键转折) |
| 不做 web demo，走 DPO 和 RL | 你定 | — | [交接卡：做了什么](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#做了什么) |
| 预训练和 SFT 各只跑 1 轮 | AI 建议 | 一晚出结果，代价是模型没训满（默认 2 轮） | [交接卡：替我做的决定 #6](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#你替我做了但我没要求的决定) |
| 用 mini 数据集 | AI 定 | 快，但效果有上限 | 同上 #4 |
| 原样使用作者的超参（例如 DPO lr 4e-8） | AI（沿用默认值） | 安全、遗忘少，但效果很细微，难以观察 | 同上 #11 |
| 改身份用 LoRA，不用全量 SFT | AI 定，你事后问清了区别 | 1 分钟、0.8MB，遗忘风险较小；但英文身份没压住，光合作用题答错了 | 同上 #9 |
| LoRA 只挂在方阵 Linear 上（q_proj、o_proj） | 作者的代码 | 实现简单，参数少；k/v/FFN 不受影响，能改的范围有限 | 从代码推断，`model_lora.py:25` |
| DPO 选 β=0.15，并保留冻结参考模型 | 作者的代码 | 防止模型跑偏；显存翻倍 | 从代码推断，`train_dpo.py:144`、`:178-181` |
| GRPO 试训从 dpo 起步，用 grpo 不用 cispo，128 题、4 个候选、生成 256、不开 think | AI（pi）定 | 5 分钟内验证链路；但不能代表全量效果 | [交接卡：替我做的决定 #14](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#你替我做了但我没要求的决定) |
| 用固定种子的 6 题对比，加上直接量训练目标（margin、reward） | AI 定 | 能证明“变了”，不能证明“好了” | [交接卡：可迁移的做法](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#可迁移的做法) |

## 7. 待决与未验证

待拍板（详见[交接卡：需要我拍板的事](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#需要我拍板的事)）：

1. 全量 GRPO 跑不跑、用什么配置
2. 下一阶段的方向（推荐先做留出评测）
3. `learn/` 和 `docs/` 是否纳入 git
4. 是否更新 Claude 记忆里的进度
5. 清理 `checkpoints/` 里的续训文件

未验证（详见[交接卡：尚未验证的假设](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md#尚未验证的假设)）：

1. 预训练数据中 27% 是指令数据（这是正则估算）
2. SFT 主要教格式、不教知识
3. 知识主要存在 FFN 里
4. LoRA 不会遗忘旧能力（反例：光合作用题答错了）
5. DPO 让回答变好了
6. GRPO 试训让回答变好了
7. 全量 GRPO 约 13 小时
8. 5070 的峰值算力约 62 TFLOPS
9. Actor Loss ≈ 0 属于正常（从代码推断）
10. 跳层实验的结论能推广到其他问题
11. 拼起来的 DPO 续训等价于从头完整训练

## 8. 怎么亲眼看到它工作

所有命令都在仓库根目录、已激活 `.venv` 的终端里运行，训练命令先 `cd trainer`。

| 想看什么 | 怎么做 | 预期 |
|---|---|---|
| 张量形状一路怎么变 | `python learn/l4_trace_shapes.py "你是谁"` | embed `(1,21,768)`，k_proj `(1,21,384)`，gate_proj `(1,21,2432)`，lm_head `(1,21,6400)`，下一个 token `'我' 65.0%` |
| SFT 只学回答 | 运行交接卡第 14 步的染色脚本 | `【不学】<\|im_start\|>user…【学】我是由jingyaogong开发…`，`总 token: 513, 参与 loss 的: 378` |
| 标签掩码怎么生成 | 在 `dataset/lm_dataset.py:102` 下断点，条件 `start > 0`；看 `start`、`end`，以及 `tokenizer.decode(input_ids[start:end])` | 解码出来是 assistant 的回答文本 |
| loss 怎么算 | 在 `model/model_minimind.py:257` 下断点，条件 `labels is not None`；看 `(y != -100).sum()` | 等于这个 batch 里参与 loss 的 token 数 |
| 预训练和 SFT 的差别 | `python eval_llm.py --weight pretrain` 和 `--weight full_sft`，选 1，问“你是谁开发的” | 前者答“阿里云”，后者答“jingyaogong” |
| LoRA 的效果 | `python learn/compare_lora.py` | 中文身份题答“小孙 / sunlaibing”；“Who are you?”仍答 Alibaba |
| DPO 和 GRPO 改了什么 | `python learn/compare_weights.py full_sft dpo`、`python learn/compare_weights.py dpo grpo_pilot` | 前者 6 题中 5 题不同，后者 2 题不同 |
| 某个权重训了多少步 | `python -c "import torch;c=torch.load('checkpoints/dpo_768_resume.pth',map_location='cpu',weights_only=True,mmap=True);print(c['epoch'],c['step'])"` | `0 4292` |
| DPO 的 loss 计算 | 在 `trainer/train_dpo.py:49` 下断点；看 `logits` | 第 1 步接近 0，loss 接近 0.693 |
| GRPO 的优势 | 在 `trainer/train_grpo.py:118` 下断点；看 `grouped_rewards`、`advantages` | 每组 4 个分数，标准化后均值约为 0 |
| 训练日志里该搜什么 | 预训练和 SFT 搜 `Epoch:[`，看 `loss:` 和 `epoch_time:`；DPO 搜 `dpo_loss:`；GRPO 搜 `Reward:`、`Adv Std:`、`KL_ref:`；续训搜 `跳过前` | 预训练从 7.5 降到 2.0；SFT 起点约 2；DPO 起点 0.69；GRPO 的 Adv Std 约 1.15 |
| 不小心跑在了 CPU 上 | 输出里搜 `oneDNN custom operations` | 出现就说明没激活 `.venv` |

## 9. 相关文档

- 仓库 `README.md`：“第0步”、“Ⅳ RL 数据”（第 444 行附近）、RLAIF 一节（第 1041 行附近，讲奖励模型）。
- `dataset/dataset.md`

## 10. 相关交接卡

- 2026-11-24 [minimind-pretrain-to-grpo-learning-path](../handoffs/2026-11-24-minimind-pretrain-to-grpo-learning-path.md)：从环境搭建开始，依次跑完预训练、SFT、LoRA 改身份、DPO 和 GRPO 试训，整理出学习方法。

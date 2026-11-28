# Human-as-an-LLM v2 🧠

> 亲自扮演一台自回归语言模型：预测下一个 Token，亲手算出你的 Cross-Entropy Loss 和困惑度。

大语言模型到底在“想”什么？与其看公式，不如自己当一回模型。

**Human-as-an-LLM** 会把一篇文档用**真实的大模型分词器**切成 Token，然后逐个遮住下一个中文 Token，让你从候选项中给出自己的预测分布（可以只报一个答案，也可以报置信度，甚至报完整概率分布）。每一步都会按你分配给真实 Token 的概率计算 Loss，最后生成一份和模型评估报告长得一模一样的成绩单：Top-1 准确率、平均交叉熵 Loss、困惑度（PPL），还有与随机盲猜基线的对比。

多玩几个 Epoch，你会直观地感受到：为什么过度自信猜错会“梯度爆炸”、为什么上下文越长预测越准、以及真实 BPE 词表为什么比单字预测难得多。

## ✨ 特性

- **真实词表**：支持 Qwen2.5、DeepSeek、GPT-4o（tiktoken `o200k_base`）、GPT-4（`cl100k_base`）等真实分词器，也可通过 `hf:<模型名>` 加载任意 HuggingFace 分词器
- **中文友好**：内置 jieba 词级分词与基础正则分词（单字级），无网络、无依赖也能玩
- **聪明的干扰项**：候选项不是随机抽的，而是按 Trigram / Bigram 真实上下文、同类别词频加权采样生成，猜起来真假难辨
- **三种预测方式**：只报编号（默认 70% 置信度）、“编号 + 置信度”、或报完整概率分布
- **完整的评估报告**：准确率、Loss、PPL、随机基线对比、评语，以及“最让你意外的瞬间”（Loss 最高的 Token 复盘）
- **多轮 Epoch**：同一段文本可反复预测，直观看到自己的 Loss 曲线下降
- **文档输入**：支持 `.docx`、`.txt`、`.md`

## 🚀 快速开始

```bash
git clone https://github.com/z6517091-a11y/human-as-an-llm.git
cd human-as-an-llm

# 零依赖模式（内置基础分词）即可直接运行
python3 human_as_an_llm.py 你的文档.docx
```

按提示选择分词器、上下文窗口大小和预测步数，即可开始扮演模型。

### 可选依赖

```bash
# GPT-4o / GPT-4 真实 BPE 词表
pip install tiktoken

# jieba 中文词级分词
pip install jieba

# Qwen2.5 / DeepSeek 等 HuggingFace 真实词表
pip install transformers
```

国内网络加载 HuggingFace 词表受限时，可加 `--hf-mirror` 使用镜像。

## 🎮 玩法说明

每一步，程序会展示上下文和若干候选 Token，你需要输入你的预测分布：

| 输入示例 | 含义 |
| --- | --- |
| `1` | 选 1 号，置信度默认 70% |
| `1 95` | 选 1 号，置信度 95% |
| `60 20 10 5 5` | 给每个候选项分配权重（会自动归一化为概率分布） |
| `s` | 跳过当前一步 |
| `q` | 提前结束并结算报告 |

⚠️ 小心过度自信：如果你给真实 Token 分配的概率接近 0，Loss 会被截断在 9.21 并提示“梯度爆炸”——这正是模型训练时最怕的事情，现在轮到你怕了。

## ⚙️ 命令行参数

```text
usage: human_as_an_llm.py [-h] [-t TOKENIZER] [-w WINDOW] [-n STEPS]
                          [-k CHOICES] [--random] [--seed SEED] [--hf-mirror]
                          [file]

  file                  docx（或 txt/md）文件路径
  -t, --tokenizer       分词器: qwen | o200k | cl100k | jieba | deepseek | basic | hf:<模型名>
  -w, --window          上下文窗口大小（默认 64）
  -n, --steps           预测步数（默认 20）
  -k, --choices         每步候选 Token 数（默认 5）
  --random              从文档随机位置开始预测
  --seed                随机种子
  --hf-mirror           使用 hf-mirror.com 镜像加载 HuggingFace 词表
```

非交互示例（用内置分词器预测 20 步）：

```bash
python3 human_as_an_llm.py example.txt -t basic -n 20
```

## 📊 示例报告

```text
====================================================================
  Human-LLM 评估报告 (Epoch 1)
====================================================================
  有效预测步数 (Tokens)   : 20
  Top-1 准确率 (Accuracy) : 9/20 (45.0%)
  平均 Cross-Entropy Loss : 1.0234 nats
  困惑度 (Perplexity, PPL): 2.78
--------------------------------------------------------------------
  [随机盲猜基准 (K=5)]   Loss = 1.6094 | PPL = 5.00
  综合评价: 训练良好的 Human-GPT！预测显著优于随机基线。
```

## 💡 适合谁

- 想真正理解 Loss / 困惑度 / 自回归生成，而不是只背定义的学生
- 讲授语言模型的老师（让学生亲手“被评估”一次，比讲十页 PPT 都管用）
- 对“人能不能打败随机基线”感到好奇的任何人

## 📄 License

MIT

# Simple LLM

用不到 150 行 PyTorch 代码，从零写一个能训练、能生成文字的 Transformer 语言模型。

适合刚学大模型、想看清楚“预训练到底在做什么”的人：输入输出长什么样，损失怎么算，训练完怎么一个字一个字地生成。没有显卡也能跑，在 M2 Max 的 CPU 上训练一次约 11 秒。

> 这是教学用的玩具模型。它只在 5 句英文上训练，能把这几句话背下来，但不会聊天，也不懂中文。

更多动画讲解见 B 站 [算法魔法师](https://space.bilibili.com/3546972082408260)。

## 快速开始

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/GottenZZP/simple_llm.git
cd simple_llm
pip install -r requirements.txt
```

**1. 训练**

```bash
python src/train_llm.py
```

```text
使用设备: cpu
EOS token ID: 2
Epoch 1, Loss: 0.5753
Epoch 2, Loss: 0.2529
Epoch 3, Loss: 0.0924
Final model saved!
Training completed!
```

模型会保存到 `checkpoints/final_model.pth`。训练数据就写在代码里，不需要另外下载。

**2. 生成**

```bash
python src/inference.py
```

输入 `2` 看预设示例，输入 `1` 自己写开头，让模型接着写。例如输入 `How are`，模型会接上 ` you doing?`。

默认只训练 3 轮，生成的句子里常有错字。想要更稳定的结果，把 `train_llm.py` 里的 `range(3)` 改成 `range(10)` 再训练一次。

每次训练的随机初始化不同，你看到的损失和文字会和上面略有出入。

## 代码导读

训练代码都在 [`src/train_llm.py`](src/train_llm.py)，建议从 `train_model()` 开始，顺着执行顺序往上看：

| 代码 | 做什么 |
| --- | --- |
| `train_model()` | 准备数据、训练 3 轮、保存模型 |
| `MiniTokenizer` | 把每个字符变成一个编号，词表共 27 个字符 |
| `MiniDataset` | 把句子错开一位，得到输入和目标：看到前面的字，预测下一个字 |
| `MiniLLM` | 词嵌入 + 位置编码 + 6 层 Transformer + 输出层，约 479 万参数 |
| `TransformerBlock` | 一层 Transformer：注意力、前馈网络、残差连接和归一化 |
| `MultiHeadAttention` | 多头注意力，用因果掩码保证每个字只能看到它前面的内容 |

[`src/inference.py`](src/inference.py) 负责加载模型并逐字生成，遇到结束符 `$` 就停下。

默认参数：

| 参数 | 值 |
| --- | --- |
| 模型维度 `d_model` | 256 |
| 注意力头数 `n_heads` | 8 |
| 层数 `n_layers` | 6 |
| 前馈维度 `d_ff` | 1024 |
| 最大长度 `max_seq_len` | 128 |
| 批大小 / 学习率 / 轮数 | 8 / 1e-3 / 3 |

## 为了简单做的取舍

看懂主流程后，可以试着自己改进这几处：

- **补齐也算进了损失。** 句子短于 128 个字符时会用编号 0 补齐，而 0 恰好也是空格的编号，所以损失数值看起来偏低。更规范的做法是单独设一个补齐符，并在计算损失时忽略它。
- **没有验证集。** 训练数据只有 5 句话重复 50 遍，损失下降只说明模型背下来了，不代表它学会了语言。
- **生成时没有缓存。** 每生成一个字都会重新计算前面的全部内容，真实的大模型会用 KV Cache 避免重复计算。

## 换成自己的数据

修改 `train_model()` 里的 `texts`。句子之间用英文逗号分隔，每句以 `$` 结尾，单句超过 128 个字符的部分会被截掉。词表会根据数据自动生成，所以换成中文句子也可以训练。

## 常见问题

**怎么用显卡训练？**
程序会自动使用 NVIDIA 显卡，其他情况用 CPU。如果有 NVIDIA 显卡却显示 `使用设备: cpu`，请到 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择对应的 CUDA 版本重新安装。

**提示“找不到模型文件”？**
先运行 `python src/train_llm.py`，并确认两个命令都是在项目根目录下执行的。

**提示“输入里没有模型认识的字符”？**
模型只认识训练数据里出现过的字符，默认数据全是英文。

**可以加载别人给的 `.pth` 文件吗？**
不建议。加载这种文件时可能会执行里面的代码，请只加载自己训练的模型。

## 许可证

[MIT](LICENSE)

# Simple LLM - 简单的大语言模型

一个基于PyTorch实现的极简Transformer语言模型，支持GPU训练和文本生成。
模型+训练代码仅在150行以内！带你一步一步实现一个简单的LLM！

## 📺 教学视频

本项目配套的详细教学视频已发布在B站：

**[👉 点击观看教学视频 - ZzPower铜匠的B站主页](https://space.bilibili.com/383863169?spm_id_from=333.1007.0.0)**

视频内容包括：
- 🎯 项目架构详解
- 🔧 环境配置和依赖安装
- 🚀 GPU训练配置
- 💡 代码实现原理
- 🎮 实际演示和效果展示

## 项目结构

```
simple_llm/
├── src/
│   ├── train_llm.py          # 模型训练脚本
│   ├── inference.py          # 推理和文本生成
│   └── generate_dataset.py   # 数据集生成
├── data/
│   └── training_sentences.txt # 训练数据
├── checkpoints/
│   └── final_model.pth       # 训练好的模型
├── requirements.txt          # 项目依赖
└── README.md                # 项目说明
```

## 功能特性

- 🚀 **GPU加速训练**: 自动检测并使用CUDA GPU进行训练
- 🧠 **Transformer架构**: 实现了多头注意力机制和前馈网络
- 📝 **文本生成**: 支持交互式文本生成和批量演示
- 📊 **训练监控**: 实时显示训练进度和GPU内存使用情况
- 🎯 **简单易用**: 开箱即用的训练和推理脚本

## 安装依赖

### 方法1: 使用requirements.txt

```bash
# 安装CPU版本
pip install -r requirements.txt

# 安装GPU版本 (推荐)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 方法2: 手动安装

```bash
# GPU版本 (推荐)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## 使用方法

### 1. 生成训练数据

```bash
python src/generate_dataset.py
```

### 2. 训练模型

```bash
python src/train_llm.py
```

训练过程中会显示：
- GPU检测信息
- 训练进度
- 损失值变化
- GPU内存使用情况

### 3. 文本生成

```bash
python src/inference.py
```

选择模式：
- **交互式对话**: 输入前缀，模型生成后续文本
- **快速演示**: 预设示例的批量生成

## 模型架构

- **词汇表**: 字符级tokenizer
- **模型维度**: 256
- **注意力头数**: 8
- **层数**: 6
- **前馈维度**: 1024
- **最大序列长度**: 128

## 系统要求

### 最低要求
- Python 3.8+
- 4GB RAM
- 1GB 存储空间

### 推荐配置
- Python 3.10+
- NVIDIA GPU (4GB+ VRAM)
- 8GB+ RAM
- CUDA 11.8+

## GPU支持

项目自动检测GPU可用性：

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

如果遇到GPU不可用的问题：

1. **检查CUDA安装**: `nvidia-smi`
2. **安装CUDA版PyTorch**: 
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```
3. **验证GPU**: 运行训练脚本查看GPU检测信息

## 训练参数

可在 `train_llm.py` 中调整：

```python
# 模型参数
vocab_size = tokenizer.vocab_size
d_model = 256          # 模型维度
n_heads = 8            # 注意力头数
n_layers = 6           # 层数
d_ff = 1024           # 前馈维度

# 训练参数
batch_size = 8         # 批次大小
learning_rate = 1e-3   # 学习率
epochs = 10            # 训练轮数
```

## 故障排除

### 常见问题

1. **CUDA不可用**
   - 确保安装了CUDA版本的PyTorch
   - 检查CUDA驱动版本兼容性

2. **内存不足**
   - 减小batch_size
   - 减小模型维度参数

3. **模型文件不存在**
   - 先运行训练脚本生成模型
   - 检查checkpoints目录

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request！

## 📊 项目统计

### ⭐ Star历史趋势

[![Star History Chart](https://api.star-history.com/svg?repos=GottenZZP/simple_llm&type=Date)](https://star-history.com/#GottenZZP/simple_llm&Date)

> 📈 实时更新的GitHub Star历史图表，展示项目受欢迎程度的变化趋势

### 📈 项目里程碑

- 🎉 **项目启动**: 实现基础Transformer架构
- 🚀 **GPU支持**: 添加CUDA训练加速
- 📺 **教学视频**: B站发布详细教程
- 🔧 **优化改进**: 持续优化训练效果
- 📚 **文档完善**: 完整的使用说明

---

<div align="center">

**感谢你的关注和支持！** ⭐

如果这个项目对你有帮助，请给个Star支持一下！

[🎬 B站教学视频](https://space.bilibili.com/383863169?spm_id_from=333.1007.0.0) | [📝 提交Issue](../../issues) | [🔀 Pull Request](../../pulls)

</div>
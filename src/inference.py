import torch
import time
import sys
from train_llm import MiniLLM, MiniTokenizer

def load_model(checkpoint_path='checkpoints/final_model.pth'):
    """加载保存的模型"""
    # 检查点里保存了 tokenizer 对象，PyTorch 2.6+ 需要显式关闭 weights_only 才能加载。
    # 这会执行文件里的代码，所以只加载自己训练的模型，不要加载来历不明的 .pth 文件。
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = MiniLLM(vocab_size=checkpoint['vocab_size'])
    model.load_state_dict(checkpoint['model_state_dict'])
    tokenizer = checkpoint['tokenizer']
    model.eval()
    return model, tokenizer

def generate_text(model, tokenizer, prompt, max_length=50, temperature=0.8):
    """生成文本序列"""
    model.eval()
    tokens = tokenizer.encode(prompt)
    if not tokens:
        raise ValueError("输入里没有模型认识的字符，请换成训练数据里出现过的英文字符")
    input_ids = torch.tensor([tokens])
    max_seq_len = model.pos_encoding.size(0)
    
    # 定义停止符
    stop_tokens = set()
    if hasattr(tokenizer, 'char_to_idx'):
        for stop_char in ['$']:
            if stop_char in tokenizer.char_to_idx:
                stop_tokens.add(tokenizer.char_to_idx[stop_char])
    
    with torch.no_grad():
        for _ in range(max_length):
            outputs = model(input_ids[:, -max_seq_len:])  # 超出最大长度时只看最近的内容
            logits = outputs[0, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            
            # 检查是否为停止符
            if next_token in stop_tokens:
                break
            
            # 添加新token
            input_ids = torch.cat([input_ids, torch.tensor([[next_token]])], dim=1)
            
            # 解码并返回新字符
            new_char = tokenizer.decode([next_token])
            if new_char:  # 确保字符有效
                yield new_char
            
            # 重复检测（备用停止条件）
            if len(input_ids[0]) > 10:
                recent_text = tokenizer.decode(input_ids[0][-10:].tolist())
                if len(set(recent_text)) < 3:  # 重复过多
                    break

def typewriter_effect(text_generator, delay=0.1):
    """打字机效果输出"""
    for char in text_generator:
        print(char, end='', flush=True)
        time.sleep(delay)
    print()  # 换行

def interactive_chat():
    """交互式对话"""
    print("正在加载模型...")
    try:
        model, tokenizer = load_model()
        print("模型加载成功！")
        print("输入 'quit' 退出程序")
        print("-" * 50)
        
        while True:
            prompt = input("\n请输入前缀: ")
            if prompt.lower() == 'quit':
                break
            
            if not prompt.strip():
                continue
                
            print(f"\n输入: {prompt}")
            print("输出: ", end='')
            
            # 生成文本并以打字机效果输出
            text_gen = generate_text(model, tokenizer, prompt, max_length=30, temperature=0.8)
            try:
                typewriter_effect(text_gen, delay=0.05)
            except ValueError as e:
                print(e)
            
    except FileNotFoundError:
        print("错误: 找不到模型文件 'checkpoints/final_model.pth'")
        print("请先运行 train_llm.py 训练模型")
    except Exception as e:
        print(f"错误: {e}")

def quick_demo():
    """快速演示"""
    model, tokenizer = load_model()
    
    demo_prompts = ["Hello", "How are", "This is"]
    
    print("=== 快速演示 ===")
    for prompt in demo_prompts:
        print(f"\n输入: {prompt}")
        print("输出: ", end='')
        text_gen = generate_text(model, tokenizer, prompt, max_length=25)
        typewriter_effect(text_gen, delay=0.08)

if __name__ == "__main__":
    print("选择模式:")
    print("1. 交互式对话")
    print("2. 快速演示")
    
    choice = input("请选择 (1/2): ").strip()
    
    if choice == '1':
        interactive_chat()
    elif choice == '2':
        try:
            quick_demo()
        except FileNotFoundError:
            print("错误: 找不到模型文件，请先训练模型")
    else:
        print("无效选择")
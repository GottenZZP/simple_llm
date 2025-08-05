import random
import json

def generate_diverse_sentences():
    """生成多样化的英文语句"""
    
    # 基础词汇
    subjects = ["I", "You", "He", "She", "We", "They", "The cat", "The dog", "My friend", "The teacher", "The student", "Everyone"]
    verbs = ["am", "is", "are", "like", "love", "enjoy", "study", "work", "play", "read", "write", "learn", "teach", "help", "create"]
    objects = ["programming", "music", "books", "movies", "games", "science", "art", "cooking", "traveling", "learning", "working", "playing"]
    adjectives = ["happy", "excited", "wonderful", "amazing", "beautiful", "interesting", "fantastic", "great", "good", "excellent", "perfect"]
    
    # 问候语
    greetings = [
        "Hello there!", "Good morning!", "Good afternoon!", "Good evening!", 
        "Hi everyone!", "Nice to meet you!", "How are you doing?", "What's up?",
        "Welcome!", "Greetings!", "Hey there!", "Good day!"
    ]
    
    # 简单陈述句
    statements = [
        "This is a simple sentence.", "Learning is fun.", "Practice makes perfect.", 
        "Knowledge is power.", "Time flies quickly.", "Life is beautiful.", 
        "Dreams come true.", "Hard work pays off.", "Every day is a new beginning.",
        "Success requires dedication.", "Friendship is valuable.", "Education is important."
    ]
    
    # 问句
    questions = [
        "What is your name?", "How old are you?", "Where do you live?", 
        "What do you like?", "How are you feeling?", "What time is it?",
        "Can you help me?", "Do you understand?", "Are you ready?", 
        "What's your favorite color?", "Where are you from?", "What do you do?"
    ]
    
    # 复合句
    compound_sentences = [
        "I like reading books and watching movies.", 
        "She studies hard because she wants to succeed.",
        "We can go to the park or stay at home.",
        "He is smart but he needs to practice more.",
        "They work together and achieve great results.",
        "Learning is challenging but very rewarding.",
        "I enjoy coding and solving problems.",
        "She loves music and plays the piano.",
        "We study English and practice speaking.",
        "He reads books and writes stories."
    ]
    
    # 生成随机组合句子
    generated_sentences = []
    
    # 添加预定义句子
    generated_sentences.extend(greetings)
    generated_sentences.extend(statements)
    generated_sentences.extend(questions)
    generated_sentences.extend(compound_sentences)
    
    # 生成随机组合
    for _ in range(50):
        subject = random.choice(subjects)
        verb = random.choice(verbs)
        obj = random.choice(objects)
        adj = random.choice(adjectives)
        
        # 不同的句子模式
        patterns = [
            f"{subject} {verb} {obj}.",
            f"{subject} {verb} very {adj}.",
            f"{subject} {verb} {adj} {obj}.",
            f"The {obj} is {adj}.",
            f"{subject} really {verb} {obj}."
        ]
        
        sentence = random.choice(patterns)
        generated_sentences.append(sentence)
    
    # 为每个句子添加结束符
    sentences_with_eos = [sentence + "$" for sentence in generated_sentences]
    
    return sentences_with_eos

def save_dataset(sentences, filename="data/training_sentences.txt"):
    """保存数据集到文件"""
    import os
    
    # 确保目录存在
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w', encoding='utf-8') as f:
        for sentence in sentences:
            f.write(sentence + '\n')
    
    print(f"Generated {len(sentences)} sentences and saved to {filename}")

def load_dataset(filename="data/training_sentences.txt"):
    """从文件加载数据集"""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            sentences = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(sentences)} sentences from {filename}")
        return sentences
    except FileNotFoundError:
        print(f"Dataset file {filename} not found. Generating new dataset...")
        sentences = generate_diverse_sentences()
        save_dataset(sentences, filename)
        return sentences

if __name__ == "__main__":
    # 生成并保存数据集
    sentences = generate_diverse_sentences()
    save_dataset(sentences)
    
    # 显示一些示例
    print("\n=== 数据集示例 ===")
    for i, sentence in enumerate(sentences[:10]):
        print(f"{i+1}. {sentence}")
    
    print(f"\n总共生成了 {len(sentences)} 个句子")
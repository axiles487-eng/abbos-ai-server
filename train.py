import json
import os
import torch
import torch.nn as nn
import torch.optim as optim

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.json")
MODEL_PATH = os.path.join(BASE_DIR, "model.pth")
VOCAB_PATH = os.path.join(BASE_DIR, "vocab.json")

class AssistantNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(AssistantNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out

def tokenize(text):
    import re
    return re.findall(r'\w+', text.lower())

def load_data():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"{DATASET_PATH} topilmadi!")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["samples"]

def train_model():
    samples = load_data()
    
    all_words = []
    answers = []
    actions = []
    
    for sample in samples:
        q = sample["question"]
        ans = sample["answer"]
        act = sample.get("action", "none")
        words = tokenize(q)
        all_words.extend(words)
        if ans not in answers:
            answers.append(ans)
            actions.append(act)
            
    vocab = sorted(list(set(all_words)))
    output_size = len(answers)
    input_size = len(vocab)
    
    print("=" * 60)
    print("PyTorch Neyron Tarmoqni O'qitish Boshlandi")
    print("=" * 60)
    print(f"Jami namunalar soni : {len(samples)} ta")
    print(f"Lug'at hajmi (Vocab): {input_size} ta so'z")
    print(f"Chiqish sinflari     : {output_size} ta javob")
    print("-" * 60)

    X_list = []
    y_list = []
    
    for sample in samples:
        q_words = tokenize(sample["question"])
        bag = [1.0 if w in q_words else 0.0 for w in vocab]
        ans_idx = answers.index(sample["answer"])
        X_list.append(bag)
        y_list.append(ans_idx)
        
    X = torch.tensor(X_list, dtype=torch.float32)
    y = torch.tensor(y_list, dtype=torch.long)
    
    hidden_size = 24
    model = AssistantNet(input_size, hidden_size, output_size)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.015)
    
    epochs = 200
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        # Loss dinamikasini terminalga chiqarish
        if (epoch + 1) == 1 or (epoch + 1) % 25 == 0:
            print(f"Epoch [{epoch+1:3d}/{epochs}] ---> Loss: {loss.item():.4f}")
            
    print("-" * 60)
    torch.save({
        "model_state": model.state_dict(),
        "vocab": vocab,
        "answers": answers,
        "actions": actions,
        "input_size": input_size,
        "hidden_size": hidden_size,
        "output_size": output_size
    }, MODEL_PATH)
    
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump({"vocab": vocab, "answers": answers, "actions": actions}, f, ensure_ascii=False, indent=2)
        
    print(f"Muvaffaqiyatli yakunlandi! Model fayli yaratildi: {MODEL_PATH}")
    print(f"Lug'at fayli yaratildi: {VOCAB_PATH}")
    print("=" * 60)

if __name__ == "__main__":
    train_model()

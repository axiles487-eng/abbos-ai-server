import json
import os
import datetime
import torch
import torch.nn.functional as F
from train import AssistantNet, tokenize, train_model, DATASET_PATH, MODEL_PATH, VOCAB_PATH

def load_trained_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VOCAB_PATH):
        print("Model hali o'qitilmagan! Avval train_model() ishga tushirilmoqda...")
        train_model()
        
    checkpoint = torch.load(MODEL_PATH, weights_only=False)
    model = AssistantNet(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["output_size"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["vocab"], checkpoint["answers"], checkpoint.get("actions", [])

def sentence_to_vector(sentence, vocab):
    tokens = tokenize(sentence)
    return [1.0 if w in tokens else 0.0 for w in vocab]

def execute_action(action_name, user_query):
    if action_name == "get_time":
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"Hozirgi vaqt: {now}"
    elif action_name == "list_files":
        try:
            files = os.listdir(os.path.dirname(os.path.abspath(__file__)))
            return "Papkadagi fayllar: " + ", ".join(files)
        except Exception as e:
            return f"Fayllarni o'qishda xatolik: {e}"
    elif action_name == "create_file":
        try:
            filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), "abbos_note.txt")
            with open(filename, "w", encoding="utf-8") as f:
                f.write(f"Yaratilgan vaqt: {datetime.datetime.now()}\nSo'rov: {user_query}\n")
            return f"'{filename}' nomli yangi fayl muvaffaqiyatli yaratildi!"
        except Exception as e:
            return f"Fayl yaratishda xatolik: {e}"
    elif action_name == "calculate":
        return "Matematik ifodani aniqlang va hisoblash moduli tayyor."
    return None

def chat():
    print("=" * 60)
    print("Abbos AI — PyTorch Yordamchi & Mustaqil Harakatlar Tizimi")
    print("Chiqish uchun 'chiqish' yoki 'exit' deb yozing.")
    print("=" * 60)
    
    model, vocab, answers, actions = load_trained_model()
    
    while True:
        try:
            user_input = input("\nSiz: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["chiqish", "exit", "quit"]:
                print("AI: Xayr! Salomat bo'ling.")
                break
                
            vec = sentence_to_vector(user_input, vocab)
            X = torch.tensor([vec], dtype=torch.float32)
            
            with torch.no_grad():
                outputs = model(X)
                probs = F.softmax(outputs, dim=1)
                confidence, pred_idx = torch.max(probs, dim=1)
                
            conf_val = confidence.item()
            ans_idx = pred_idx.item()
            
            if conf_val < 0.60:
                print(f"AI: Kechirasiz, bu savolga aniq javob topolmadim (Ishonch: {conf_val*100:.1f}%).")
                correct_ans = input("Iltimos, ushbu savolga to'g'ri javobni kiriting: ").strip()
                if correct_ans:
                    category = input("Bu qaysi toifaga tegishli? (masalan: umumiy): ").strip().lower() or "umumiy"
                    
                    with open(DATASET_PATH, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    data["samples"].append({
                        "question": user_input.lower(),
                        "answer": correct_ans,
                        "category": category,
                        "action": "none"
                    })
                    with open(DATASET_PATH, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                        
                    print("Rahmat! Yangi bilim qo'shildi va model qayta o'qitilmoqda...")
                    train_model()
                    
                    model, vocab, answers, actions = load_trained_model()
                    print("AI: Model yangilandi!")
            else:
                reply = answers[ans_idx]
                action = actions[ans_idx] if ans_idx < len(actions) else "none"
                
                print(f"AI: {reply} (Ishonch: {conf_val*100:.1f}%)")
                if action != "none":
                    action_result = execute_action(action, user_input)
                    if action_result:
                        print(f"[Harakat natijasi]: {action_result}")
                        
        except (KeyboardInterrupt, EOFError):
            print("\nAI: Xayr!")
            break

if __name__ == "__main__":
    chat()

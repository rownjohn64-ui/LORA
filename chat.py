from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# Загружаем базовую модель
base_model_name = "sberbank-ai/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(base_model_name)

# Загружаем обученный LoRA-адаптер
model = PeftModel.from_pretrained(model, "./lora_adapter")


# Функция генерации ответа
def ask(question, max_new_tokens=100):
    prompt = f"Вопрос: {question}\nОтвет:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1
        )

    answer = tokenizer.decode(output[0], skip_special_tokens=True)
    # Убираем вопрос из ответа
    answer = answer.replace(prompt, "").strip()
    return answer


# Простой чат
print("=" * 50)
print("Чат с дообученной моделью (дружелюбный учитель Python)")
print("Напишите 'выход' для завершения")
print("=" * 50)

while True:
    user_input = input("\n👨‍🎓 Вы: ")
    if user_input.lower() in ["выход", "exit", "quit"]:
        print("До свидания!")
        break
    response = ask(user_input)
    print(f"🤖 Модель: {response}")
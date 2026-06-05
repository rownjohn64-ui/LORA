from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

base_model_name = "sberbank-ai/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(base_model_name)


def ask_without_lora(question, max_new_tokens=80):
    # Формируем промпт
    prompt = f"Вопрос: {question}\nОтвет:"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,  # ниже → более предсказуемый ответ
            top_p=0.85,
            repetition_penalty=1.2,  # выше → меньше повторов
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            early_stopping=True
        )

    # Декодируем
    full_response = tokenizer.decode(output[0], skip_special_tokens=True)

    # Извлекаем только то, что после "Ответ:"
    if "Ответ:" in full_response:
        answer = full_response.split("Ответ:", 1)[1].strip()
    else:
        answer = full_response.strip()

    # Обрезаем, если модель начала задавать свой вопрос
    if "?" in answer and len(answer.split("?")[0]) < 50:
        answer = answer.split("?")[0] + "?"

    return answer


print("=" * 60)
print("МОДЕЛЬ БЕЗ ДООБУЧЕНИЯ (базовая, сухая)")
print("=" * 60)

questions = [
    "Что такое переменная в Python?",
    "Что такое список в Python?",
    "Как создать функцию?"
]

for q in questions:
    print(f"\n👨‍🎓 Вопрос: {q}")
    answer = ask_without_lora(q)
    print(f"🤖 Ответ: {answer}")
    print("-" * 60)
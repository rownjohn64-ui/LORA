import json
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import torch

print("1. Загружаем модель...")
model_name = "sberbank-ai/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

print("2. Загружаем датасет...")
with open("dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

def format_example(example):
    return f"Вопрос: {example['instruction']}\nОтвет: {example['output']}"

texts = [format_example(ex) for ex in data]
dataset = Dataset.from_dict({"text": texts})

def tokenize_function(examples):
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

print(f"   Датасет: {len(tokenized_dataset)} примеров")

print("3. Настраиваем LoRA...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                             # Увеличил ранг для лучшего обучения
    lora_alpha=32,
    target_modules=["c_attn"],
    lora_dropout=0.1,
    bias="none"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

print("4. Запускаем обучение...")
training_args = TrainingArguments(
    output_dir="./lora_adapter",
    num_train_epochs=5,                # Увеличил до 5 эпох
    per_device_train_batch_size=2,
    save_steps=50,
    logging_steps=10,
    learning_rate=3e-4,                # Чуть выше learning rate
    warmup_steps=10,
    weight_decay=0.01,
    report_to="none",
    fp16=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

trainer.train()

print("5. Сохраняем модель...")
model.save_pretrained("./lora_adapter")
tokenizer.save_pretrained("./lora_adapter")
print("✅ ГОТОВО! LoRA-адаптер сохранён в ./lora_adapter")
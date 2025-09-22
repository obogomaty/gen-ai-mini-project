# fine_tune.py
import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType
import torch

BASE_MODEL = os.environ.get("BASE_MODEL", "distilgpt2")  # small test model
OUT = "finetuned_legal"

def prepare_dataset(path="data/finetune.jsonl"):
    # expects instruction-style jsonl but for simplicity we map to text
    ds = load_dataset("json", data_files=path, split="train")
    def to_text(ex):
        prompt = f"### Instruction:\n{ex.get('instruction','')}\n\n### Input:\n{ex.get('input','')}\n\n### Response:\n{ex.get('output','')}"
        return {"text": prompt}
    return ds.map(to_text, remove_columns=ds.column_names)

def main():
    ds = prepare_dataset()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=512)
    tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1
    )
    model = get_peft_model(model, peft_config)

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=OUT,
        per_device_train_batch_size=2,
        num_train_epochs=1,
        logging_steps=5,
        save_total_limit=1,
        fp16=False
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator
    )
    trainer.train()
    trainer.save_model(OUT)
    print("Saved fine-tuned model to", OUT)

if __name__ == "__main__":
    # Warning: real training needs GPU for sensible speed; this is a demo.
    main()


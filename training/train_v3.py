from datasets import load_dataset, concatenate_datasets, DatasetDict
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding, set_seed)
from sklearn.metrics import f1_score

set_seed(42)
base = "distilroberta-base"
tok = AutoTokenizer.from_pretrained(base)

def split(name, frac):
    d = load_dataset(name, split="train").select_columns(["text", "label"])
    return d.train_test_split(test_size=frac, seed=42)

d = split("deepset/prompt-injections", 0.15)
x = split("xTRam1/safe-guard-prompt-injection", 0.1)

data = DatasetDict({
    "train": concatenate_datasets([d["train"]] * 5 + [x["train"]]),
    "validation": concatenate_datasets([d["test"], x["test"]])})
data = data.map(lambda b: tok(b["text"], truncation=True, max_length=512), batched=True)

trainer = Trainer(
    model=AutoModelForSequenceClassification.from_pretrained(base, num_labels=2),
    args=TrainingArguments("promptvex-v3", num_train_epochs=3, learning_rate=2e-5,
        per_device_train_batch_size=16, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1", report_to="none"),
    train_dataset=data["train"], eval_dataset=data["validation"],
    processing_class=tok, data_collator=DataCollatorWithPadding(tok),
    compute_metrics=lambda p: {"f1": f1_score(p[1], p[0].argmax(-1))})

trainer.train()
trainer.save_model("promptvex-v3")

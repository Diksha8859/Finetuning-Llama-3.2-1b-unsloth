import os
import json
import torch
import random
from datetime import datetime
from collections import defaultdict
from datasets import load_dataset, Dataset
from unsloth import FastLanguageModel, is_bfloat16_supported, UnslothTrainer, UnslothTrainingArguments
from sklearn.model_selection import KFold
from torch.utils.tensorboard import SummaryWriter
 
MODEL_NAME = "unsloth/Llama-3.2-1B"
DATASET_PATH = "/home/shtlp_0010/Desktop/Fine Tune Llama3.2-1b/src/data/data.json"
OUTPUT_DIR = "/home/shtlp_0010/Desktop/Fine Tune Llama3.2-1b/src/outputs"
VERSIONS_DIR = f"{OUTPUT_DIR}/versions"
TENSORBOARD_LOGDIR = f"{OUTPUT_DIR}/tensorboard_logs"
SEED = 3407
KFOLDS = 5  
 
TRAIN_PARAMS = {
    "max_seq_length": 256,
    "dtype": torch.float16,
    "load_in_4bit": False,
    "train_batch_size": 8,
    "eval_batch_size": 8,
    "grad_accumulation": 4,
    "num_epochs": 3,
    "learning_rate": 2e-4,
    "warmup_steps": 250,
    "weight_decay": 0.01,
    "lr_scheduler": "cosine",
}
 
LORA_CONFIG = {
    "r": 32,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "bias": "none",
    "use_gradient_checkpointing": "unsloth",
    "use_rslora": True,
    "loftq_config": None,
}
 
def create_version_directory():
    os.makedirs(VERSIONS_DIR, exist_ok=True)
    os.makedirs(TENSORBOARD_LOGDIR, exist_ok=True)
    
    existing_versions = [d for d in os.listdir(VERSIONS_DIR) if d.startswith("model_v")]
    existing_versions.sort(key=lambda x: int(x.split("_v")[-1]) if x.split("_v")[-1].isdigit() else 0)
    new_version_number = 1 if not existing_versions else int(existing_versions[-1].split("_v")[-1]) + 1
    model_version_path = f"{VERSIONS_DIR}/model_v{new_version_number}"
    tensorboard_version_path = f"{TENSORBOARD_LOGDIR}/model_v{new_version_number}"
    os.makedirs(model_version_path, exist_ok=True)
    os.makedirs(tensorboard_version_path, exist_ok=True)
    return model_version_path, tensorboard_version_path, new_version_number
 
 
def load_and_prepare_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=TRAIN_PARAMS["max_seq_length"],
        dtype=TRAIN_PARAMS["dtype"],
        load_in_4bit=TRAIN_PARAMS["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(model, **LORA_CONFIG)
    return model, tokenizer
 
def format_prompts(examples):
    eos_token = tokenizer.eos_token
    return {"text": [
        f"Intent Classification Data\n### Sentence: {s}\n\n### Intent:\n{i}{eos_token}"
        for s, i in zip(examples["sentence"], examples["intent"])
    ]}
 
def prepare_datasets():
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
 
    intent_groups = defaultdict(list)
    for example in dataset:
        intent_groups[example["intent"]].append(example)
 
    train_data, valid_data, test_data = [], [], []
 
    random.seed(SEED)
 
    for intent, examples in intent_groups.items():
        random.shuffle(examples)
 
        n = len(examples)
        train_split = int(0.7 * n)
        test_split = int(0.15 * n)
        valid_split = n - train_split - test_split
 
        train_data.extend(examples[:train_split])
        test_data.extend(examples[train_split:train_split + test_split])
        valid_data.extend(examples[train_split + test_split:])
 
    train_dataset = Dataset.from_list(train_data)
    valid_dataset = Dataset.from_list(valid_data)
    test_dataset = Dataset.from_list(test_data)
 
    columns_to_remove = train_dataset.column_names
 
    return (
        train_dataset.map(format_prompts, batched=True, remove_columns=columns_to_remove, num_proc=4),
        valid_dataset.map(format_prompts, batched=True, remove_columns=columns_to_remove, num_proc=4),
        test_dataset.map(format_prompts, batched=True, remove_columns=columns_to_remove, num_proc=4),
    )
 
def save_jsonl(dataset, path):
    with open(path, "w", encoding="utf-8") as f:
        for entry in dataset:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
 
def train_model(model, tokenizer, train_dataset, valid_dataset, model_version_path, tensorboard_version_path):
    trainer = UnslothTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        max_seq_length=TRAIN_PARAMS["max_seq_length"],
        dataset_num_proc=2,
        args=UnslothTrainingArguments(
            per_device_train_batch_size=TRAIN_PARAMS["train_batch_size"],
            per_device_eval_batch_size=TRAIN_PARAMS["eval_batch_size"],
            gradient_accumulation_steps=TRAIN_PARAMS["grad_accumulation"],
            num_train_epochs=TRAIN_PARAMS["num_epochs"],
            learning_rate=TRAIN_PARAMS["learning_rate"],
            fp16=True,
            bf16=False,
            weight_decay=TRAIN_PARAMS["weight_decay"],
            lr_scheduler_type=TRAIN_PARAMS["lr_scheduler"],
            output_dir=model_version_path,
            seed=SEED,
            report_to="tensorboard",
            logging_dir=tensorboard_version_path,
            logging_steps=10,
            group_by_length=True,
            disable_tqdm=False,
            optim="adamw_torch",
            save_total_limit=1,
            save_strategy="steps",
            save_steps=100,
            eval_strategy="steps",
            eval_steps=100,
            # max_steps=300,
            load_best_model_at_end=True,  
        ),
    )
    trainer.train()
    return trainer
 
def apply_kfold_cross_validation(dataset, k=KFOLDS):
    kf = KFold(n_splits=k, shuffle=True, random_state=SEED)
    dataset_list = list(dataset)
 
    for fold, (train_index, val_index) in enumerate(kf.split(dataset_list)):
        print(f"Processing Fold {fold+1}/{k}...")
 
        train_data = [dataset_list[i] for i in train_index]
        val_data = [dataset_list[i] for i in val_index]
 
        train_dataset = Dataset.from_list(train_data)
        valid_dataset = Dataset.from_list(val_data)
 
        yield train_dataset, valid_dataset
        
def save_metadata(model_version_path, new_version_number, train_dataset, valid_dataset, test_dataset):
    metadata = {
        "version": f"model_v{new_version_number}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": MODEL_NAME,
        "max_seq_length": TRAIN_PARAMS["max_seq_length"],
        "learning_rate": TRAIN_PARAMS["learning_rate"],
        "epochs": TRAIN_PARAMS["num_epochs"],
        "batch_size": TRAIN_PARAMS["train_batch_size"],
        "weight_decay": TRAIN_PARAMS["weight_decay"],
        "lora_config": LORA_CONFIG,
        "dataset_train_size": len(train_dataset),
        "dataset_valid_size": len(valid_dataset),
        "dataset_test_size": len(test_dataset),
    }
    metadata_path = f"{model_version_path}/metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    return metadata
 
 
def main():
    model_version_path, tensorboard_version_path, new_version_number = create_version_directory()
    global model, tokenizer
    model, tokenizer = load_and_prepare_model()
 
    train_dataset, valid_dataset, test_dataset = prepare_datasets()
 
    save_jsonl(train_dataset, f"{model_version_path}/train_dataset.jsonl")
    save_jsonl(valid_dataset, f"{model_version_path}/valid_dataset.jsonl")
    save_jsonl(test_dataset, f"{model_version_path}/test_dataset.jsonl")  
    save_metadata(model_version_path, new_version_number, train_dataset, valid_dataset, test_dataset)
 
    for fold, (train_fold, valid_fold) in enumerate(apply_kfold_cross_validation(train_dataset, KFOLDS)):
        print(f"Training on Fold {fold+1}/{KFOLDS}...")
        trainer = train_model(model, tokenizer, train_fold, valid_fold, model_version_path, tensorboard_version_path)
 
    print(f"Fine-tuned model saved at {model_version_path}/model")
 
if __name__ == "__main__":
    main()
 
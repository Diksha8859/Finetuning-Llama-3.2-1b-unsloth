import os
import json
import torch
import logging
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class IntentClassifier:
    def __init__(self, model_version="model_v6"):
        self.base_dir = f"/home/shorthills/projects/nextiva/diksha_work/finetune_using_unsloth/src/outputs/versions/{model_version}"
        self.model_path = os.path.join(self.base_dir, "checkpoint-400")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.eval_dir = os.path.join(self.base_dir, "evaluation_results")
        os.makedirs(self.eval_dir, exist_ok=True)
        
        self.datasets = {
            "Train": os.path.join(self.base_dir, "train_dataset.jsonl"),
            "Validation": os.path.join(self.base_dir, "valid_dataset.jsonl"),
            "Test": os.path.join(self.base_dir, "test_dataset.jsonl"),
        }
        logging.info(f"Model loaded from: {self.model_path}")
    
    def classify_intent(self, sentence):
        input_text = f"Intent Classification Data\n### Sentence: {sentence}\n\n### Intent:\n"
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=20)
        
        predicted_intent = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        predicted_intent = predicted_intent.split("### Intent:")[-1].strip()
        return predicted_intent.replace("<|end_of_text|>", "").strip()
    
    def evaluate_dataset(self, dataset_name, file_path):
        test_data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line.strip())
                text = data.get("text", "")
                if "### Sentence:" in text and "### Intent:" in text:
                    sentence = text.split("### Sentence:")[-1].split("\n\n### Intent:")[0].strip()
                    actual_intent = text.split("### Intent:\n")[-1].replace("<|end_of_text|>", "").strip()
                    test_data.append((sentence, actual_intent))
        
        correct_predictions, mismatched_cases, matched_cases = 0, [], []
        total_samples = len(test_data)
        logging.info(f"Evaluating {dataset_name} dataset...")
        
        for sentence, actual_intent in tqdm(test_data, desc=f"Processing {dataset_name}", unit="sample"):
            predicted_intent = self.classify_intent(sentence)
            is_correct = predicted_intent == actual_intent
            
            if is_correct:
                correct_predictions += 1
                matched_cases.append({"sentence": sentence, "intent": actual_intent})
            else:
                mismatched_cases.append({"sentence": sentence, "true_intent": actual_intent, "predicted_intent": predicted_intent})
        
        accuracy = (correct_predictions / total_samples * 100) if total_samples > 0 else 0
        logging.info(f"{dataset_name.capitalize()} Accuracy: {accuracy:.2f}%")
        
        self.save_results(dataset_name, mismatched_cases, matched_cases)
        return accuracy
    
    def save_results(self, dataset_name, mismatched_cases, matched_cases):
        mismatch_file = os.path.join(self.eval_dir, f"{dataset_name.lower()}_mismatched_cases.json")
        match_file = os.path.join(self.eval_dir, f"{dataset_name.lower()}_matched_cases.json")
        
        with open(mismatch_file, "w", encoding="utf-8") as f:
            json.dump(mismatched_cases, f, indent=4)
        logging.info(f"{dataset_name} mismatched cases saved to {mismatch_file}")
        
        with open(match_file, "w", encoding="utf-8") as f:
            json.dump(matched_cases, f, indent=4)
        logging.info(f"{dataset_name} matched cases saved to {match_file}")
    
    def plot_accuracy_graphs(self, accuracies):
        plt.figure(figsize=(10, 5))
        datasets = list(accuracies.keys())
        acc_values = list(accuracies.values())
        
        plt.bar(datasets, acc_values, color=['blue', 'orange', 'green'])
        plt.xlabel("Dataset")
        plt.ylabel("Accuracy (%)")
        plt.title("Intent Classification Accuracy by Dataset")
        plt.ylim(0, 100)
        
        for i, acc in enumerate(acc_values):
            plt.text(i, acc + 2, f"{acc:.2f}%", ha='center', fontsize=12, fontweight='bold')
        
        plt.savefig(os.path.join(self.eval_dir, "accuracy_graph.png"))
        plt.show()
        logging.info("Accuracy graph saved")
    
    def run_evaluation(self):
        accuracies = {name: self.evaluate_dataset(name, path) for name, path in self.datasets.items()}
        print("\n" + "="*40)
        print(f"{'Dataset':<15}{'Accuracy (%)':<10}")
        print("="*40)
        for dataset, acc in accuracies.items():
            print(f"{dataset:<15}{acc:.2f}%")
        print("="*40)
        self.plot_accuracy_graphs(accuracies)

if __name__ == "__main__":
    classifier = IntentClassifier("model_v6")
    classifier.run_evaluation()

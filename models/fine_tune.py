# models/fine_tune.py
"""
Fine-tune DistilRoBERTa on GoEmotions using Hugging Face Trainer.
Backwards-compatible with both old and new transformers versions.
"""

import os
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    RobertaConfig
)
from utils.logger import setup_logger
from utils.plotter import plot_training_curves
from torch import nn
import torch
import inspect
from collections import Counter

logger = setup_logger("fine_tune")


def compute_metrics_fn(p):
    """Compute accuracy and F1 metrics for model evaluation."""
    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")
    preds = np.argmax(p.predictions, axis=1)
    acc = accuracy.compute(predictions=preds, references=p.label_ids)["accuracy"]
    f1score = f1.compute(predictions=preds, references=p.label_ids, average="weighted")[
        "f1"
    ]
    return {"accuracy": acc, "f1": f1score}


def run_training(
    model_name="distilroberta-base",  # Using base model instead of pre-trained emotion model
    dataset_name="go_emotions",
    subset="simplified",
    output_dir="./models/fine_tuned_emotion_model",
    num_train_epochs=5,  # Increased epochs
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    save_total_limit=2,
):
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Loading dataset...")
    ds = load_dataset(dataset_name, subset)
    
    # Print dataset info
    logger.info(f"Dataset features: {ds['train'].features}")
    logger.info(f"Sample labels: {ds['train']['labels'][:10]}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # --- Tokenize dataset ---
    logger.info("Tokenizing dataset...")
    ds = ds.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
        ),
        batched=True,
    )

    token_columns = ["input_ids", "attention_mask"]

    # --- Label Handling (force single integer labels) ---
    # GoEmotions has multi-label lists, we need to convert to single label
    def convert_to_single_label(example):
        lbl = example.get("labels", None)
        if lbl is None:
            return {"labels": 27}  # Default to neutral
        if isinstance(lbl, list):
            # Take first label if it's a list (GoEmotions provides sorted by relevance)
            return {"labels": int(lbl[0]) if len(lbl) > 0 else 27}
        # Already a single value
        return {"labels": int(lbl)}
    
    # Apply the conversion
    ds = ds.map(convert_to_single_label)
    
    # Analyze label distribution
    train_labels = ds["train"]["labels"]
    label_counts = Counter(train_labels)
    logger.info(f"Label distribution: {label_counts}")
    logger.info(f"Total unique labels: {len(label_counts)}")

    # --- Determine number of unique labels ---
    labels_flat = []
    for s in ["train", "validation", "test"]:
        if s in ds and "labels" in ds[s].column_names:
            labels_flat.extend(ds[s]["labels"])
    num_labels = len(set(int(x) for x in labels_flat))
    
    # Set format - include labels for training
    for split in ds.keys():
        ds[split].set_format(type="torch", columns=token_columns + ["labels"])
    
    if num_labels != 28:
        logger.warning(f"Expected 28 labels for GoEmotions simplified, but got {num_labels}")
        logger.info(f"Found labels: {sorted(set(labels_flat))}")
        # Force 28 labels for GoEmotions simplified
        num_labels = 28

    logger.info(f"Using num_labels={num_labels}")

    # --- Model Setup ---
    logger.info("Loading model with correct configuration...")
    
    # Load the config first to understand the model architecture
    config = RobertaConfig.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="single_label_classification",
        id2label={i: f"label_{i}" for i in range(num_labels)},
        label2id={f"label_{i}": i for i in range(num_labels)}
    )
    
    # Load the model with the updated config
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True
    )
    
    logger.info(f"Model classifier shape: {model.classifier.out_proj.weight.shape}")

    # --- Training Arguments (auto compatible) ---
    arg_fields = inspect.signature(TrainingArguments.__init__).parameters.keys()

    args_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=0.01,
        save_total_limit=save_total_limit,
        logging_steps=100,
        learning_rate=1e-5,  # Lower learning rate for fine-tuning
        warmup_steps=500,
    )

    # Optional arguments (depends on installed transformers version)
    if "evaluation_strategy" in arg_fields:
        args_kwargs["evaluation_strategy"] = "epoch"
    if "save_strategy" in arg_fields:
        args_kwargs["save_strategy"] = "epoch"
    if "logging_strategy" in arg_fields:
        args_kwargs["logging_strategy"] = "steps"
    if "load_best_model_at_end" in arg_fields:
        args_kwargs["load_best_model_at_end"] = True
        args_kwargs["metric_for_best_model"] = "eval_f1"
    if "push_to_hub" in arg_fields:
        args_kwargs["push_to_hub"] = False
    if "report_to" in arg_fields:
        args_kwargs["report_to"] = "none"

    args = TrainingArguments(**args_kwargs)

    # --- Trainer ---
    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": ds["train"],
        "eval_dataset": ds["validation"],
        "compute_metrics": compute_metrics_fn,
    }
    
    # Check which parameter name to use for tokenizer
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    # --- Train ---
    logger.info("Starting training...")
    train_result = trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # --- Evaluate ---
    metrics = trainer.evaluate(ds["validation"])
    logger.info(f"Evaluation metrics: {metrics}")
    
    # Test prediction on sample texts
    logger.info("Testing model on sample texts...")
    test_texts = [
        "I am so happy today!",
        "This makes me very angry",
        "I feel sad about this news"
    ]
    
    for text in test_texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_label = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred_label].item()
        logger.info(f"Text: '{text}' -> Predicted: {pred_label}, Confidence: {confidence:.3f}")

    # --- Plot Training Curves ---
    history = {"train_loss": [], "eval_loss": [], "train_accuracy": [], "eval_accuracy": []}
    try:
        for entry in trainer.state.log_history:
            if "loss" in entry:
                history["train_loss"].append(entry["loss"])
            if "eval_loss" in entry:
                history["eval_loss"].append(entry["eval_loss"])
            if "eval_accuracy" in entry:
                history["eval_accuracy"].append(entry["eval_accuracy"])
    except Exception as e:
        logger.warning(f"Could not parse trainer logs for plots: {e}")

    plot_paths = plot_training_curves(history, out_dir=os.path.join(output_dir, "plots"))
    logger.info(f"Saved training plots: {plot_paths}")

    return {
        "train_result": str(train_result),
        "metrics": metrics,
        "plots": plot_paths,
    }
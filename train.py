"""
Script principal para fine-tuning de BERT en clasificación de sentimiento.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate
import torch

# Configuración
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"  # BERT en español
NUM_LABELS = 3  # negativo, neutral, positivo
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
OUTPUT_DIR = "./model_output"
DATA_PATH = "data/train_data.csv"


def load_and_prepare_data(data_path: str) -> DatasetDict:
    """Carga y prepara el dataset para entrenamiento."""
    print(f"Cargando datos desde {data_path}...")
    df = pd.read_csv(data_path)
    
    # Split train/validation/test
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['label'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['label'])
    
    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")
    
    # Convertir a Dataset de HuggingFace
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']], preserve_index=False)
    val_dataset = Dataset.from_pandas(val_df[['text', 'label']], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']], preserve_index=False)
    
    return DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })


def tokenize_function(examples, tokenizer):
    """Tokeniza los textos."""
    return tokenizer(
        examples["text"],
        padding=False,  # El DataCollator se encarga del padding
        truncation=True,
        max_length=MAX_LENGTH
    )


def compute_metrics(eval_pred):
    """Calcula métricas de evaluación."""
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="weighted")
    
    return {
        "accuracy": accuracy["accuracy"],
        "f1": f1["f1"]
    }


def main():
    # Verificar si hay GPU disponible
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Usando dispositivo: {device}")
    
    # Cargar tokenizer y modelo
    print(f"\nCargando modelo base: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label={0: "NEGATIVO", 1: "NEUTRAL", 2: "POSITIVO"},
        label2id={"NEGATIVO": 0, "NEUTRAL": 1, "POSITIVO": 2}
    )
    
    # Cargar y preparar datos
    dataset_dict = load_and_prepare_data(DATA_PATH)
    
    # Tokenizar datasets
    print("\nTokenizando datasets...")
    tokenized_datasets = dataset_dict.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )
    
    # Data collator para padding dinámico
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Configurar argumentos de entrenamiento
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir="./logs",
        logging_steps=50,
        report_to="none",  # Desactivar wandb/tensorboard
        seed=42,
    )
    
    # Crear Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Entrenar
    print("\n" + "="*50)
    print("INICIANDO ENTRENAMIENTO")
    print("="*50)
    trainer.train()
    
    # Evaluar en test set
    print("\n" + "="*50)
    print("EVALUACIÓN EN TEST SET")
    print("="*50)
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"Accuracy: {test_results['eval_accuracy']:.4f}")
    print(f"F1 Score: {test_results['eval_f1']:.4f}")
    
    # Guardar modelo final
    final_model_path = os.path.join(OUTPUT_DIR, "final_model")
    print(f"\nGuardando modelo final en {final_model_path}")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    print("\n¡Entrenamiento completado!")
    print(f"Modelo guardado en: {final_model_path}")


if __name__ == "__main__":
    main()

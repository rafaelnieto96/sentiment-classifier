# Clasificador de Sentimiento con HuggingFace 🤖

Proyecto de fine-tuning de BERT en español para clasificación de sentimiento en reseñas de productos.

## 📁 Estructura del Proyecto

```
sentiment-classifier/
├── data/                    # Carpeta para datasets
│   └── train_data.csv       # Datos de entrenamiento (generados)
├── model_output/            # Modelo entrenado (se crea al entrenar)
├── generate_data.py         # Genera datos sintéticos de ejemplo
├── train.py                 # Script principal de entrenamiento
├── predict.py               # Script de inferencia
├── scrape_amazon.py         # (Opcional) Scraper de Amazon
├── requirements.txt         # Dependencias
└── README.md                # Este archivo
```

## 🚀 Quick Start

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2. Generar datos de entrenamiento

```bash
mkdir -p data
python generate_data.py
```

Esto genera 1500 reseñas sintéticas balanceadas (500 por clase).

### 3. Entrenar el modelo

```bash
python train.py
```

El entrenamiento:
- Descarga BERT en español (`dccuchile/bert-base-spanish-wwm-cased`)
- Hace fine-tuning con tus datos
- Evalúa en test set
- Guarda el modelo en `./model_output/final_model`

**Tiempo estimado:** ~5-10 min en GPU, ~30-60 min en CPU

### 4. Usar el modelo

```bash
python predict.py
```

Incluye ejemplos de predicción y modo interactivo.

## 📊 Detalles Técnicos

### Modelo Base
- **BERT en español**: `dccuchile/bert-base-spanish-wwm-cased`
- Entrenado en corpus de Wikipedia y otras fuentes en español
- Ideal para tareas de NLP en español

### Configuración de Entrenamiento
- **Epochs:** 3
- **Batch size:** 16
- **Learning rate:** 2e-5
- **Max length:** 128 tokens
- **Optimizer:** AdamW con weight decay

### Clases de Sentimiento
- `0` = NEGATIVO (1-2 estrellas)
- `1` = NEUTRAL (3 estrellas)
- `2` = POSITIVO (4-5 estrellas)

## 🔧 Personalización

### Usar datos reales de Amazon

1. Edita `scrape_amazon.py` con ASINs de productos reales
2. Ejecuta: `python scrape_amazon.py`
3. Modifica `DATA_PATH` en `train.py` a `"data/amazon_reviews.csv"`
4. Re-entrena el modelo

### Cambiar modelo base

En `train.py`, modifica `MODEL_NAME`:

```python
# Opciones para español:
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"  # Default
MODEL_NAME = "PlanTL-GOB-ES/roberta-base-bne"        # RoBERTa español
MODEL_NAME = "bert-base-multilingual-cased"           # BERT multilingüe

# Para inglés:
MODEL_NAME = "bert-base-uncased"
MODEL_NAME = "distilbert-base-uncased"  # Más rápido
```

### Ajustar hiperparámetros

En `train.py`:

```python
BATCH_SIZE = 16      # Reducir si hay problemas de memoria
EPOCHS = 3           # Aumentar para más entrenamiento
LEARNING_RATE = 2e-5 # Estándar para fine-tuning de BERT
MAX_LENGTH = 128     # Máximo de tokens por texto
```

## 📈 Métricas

El script evalúa:
- **Accuracy**: Porcentaje de predicciones correctas
- **F1 Score (weighted)**: Media ponderada del F1 por clase

Con datos sintéticos, esperarás >95% accuracy (los patrones son muy claros).
Con datos reales, 75-85% es un buen resultado.

## 🐛 Troubleshooting

### Error: CUDA out of memory
```python
BATCH_SIZE = 8  # Reducir batch size
```

### Entrenamiento muy lento
- Usa GPU si es posible
- Reduce `MAX_LENGTH` a 64
- Usa modelo más pequeño: `distilbert-base-multilingual-cased`

### Modelo no aprende
- Verifica que los datos estén balanceados
- Aumenta epochs a 5-10
- Revisa que los labels sean correctos (0, 1, 2)

## 📦 Despliegue

### API con FastAPI

```python
from fastapi import FastAPI
from predict import load_classifier, predict_sentiment

app = FastAPI()
classifier = load_classifier()

@app.post("/predict")
def predict(text: str):
    return predict_sentiment(text, classifier)
```

### Docker

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "predict.py"]
```

## 🎯 Próximos Pasos

1. **Más datos**: Scrapea más productos para dataset más robusto
2. **Data augmentation**: Usa back-translation o sinónimos
3. **Multi-task learning**: Añade clasificación de aspectos (precio, calidad, envío)
4. **Deployment**: Despliega en AWS Lambda o como servicio en ECS
5. **MLOps**: Añade MLflow para tracking de experimentos

## 📚 Referencias

- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [BERT en Español](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased)
- [Fine-tuning Tutorial](https://huggingface.co/docs/transformers/training)

---

**Autor**: Rafa  
**Fecha**: 2025

"""
Script para hacer predicciones con el modelo entrenado.
"""
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import torch


def load_classifier(model_path: str = "./model_output/final_model"):
    """Carga el modelo entrenado como pipeline de clasificación."""
    print(f"Cargando modelo desde {model_path}...")
    
    # Cargar modelo y tokenizer explícitamente
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    
    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1
    )
    
    return classifier


def predict_sentiment(text: str, classifier) -> dict:
    """
    Predice el sentimiento de un texto.
    
    Returns:
        dict con 'label' y 'score'
    """
    result = classifier(text)[0]
    return {
        "texto": text,
        "sentimiento": result["label"],
        "confianza": f"{result['score']:.2%}"
    }


def predict_batch(texts: list, classifier) -> list:
    """Predice el sentimiento de múltiples textos."""
    results = classifier(texts)
    
    predictions = []
    for text, result in zip(texts, results):
        predictions.append({
            "texto": text[:50] + "..." if len(text) > 50 else text,
            "sentimiento": result["label"],
            "confianza": f"{result['score']:.2%}"
        })
    
    return predictions


def interactive_mode(classifier):
    """Modo interactivo para probar el modelo."""
    print("\n" + "="*50)
    print("MODO INTERACTIVO")
    print("Escribe una reseña y te diré el sentimiento.")
    print("Escribe 'salir' para terminar.")
    print("="*50)
    
    while True:
        text = input("\nTu reseña: ").strip()
        
        if text.lower() in ['salir', 'exit', 'quit']:
            print("¡Hasta luego!")
            break
        
        if not text:
            print("Por favor, escribe algo.")
            continue
        
        result = predict_sentiment(text, classifier)
        print(f"\n📊 Sentimiento: {result['sentimiento']}")
        print(f"📈 Confianza: {result['confianza']}")


def main():
    # Cargar modelo
    classifier = load_classifier()
    
    # Ejemplos de prueba
    test_reviews = [
        "Este producto es una maravilla, funciona perfectamente y llegó antes de tiempo.",
        "Muy decepcionado, se rompió a los dos días de uso. No lo recomiendo.",
        "Está bien, cumple su función pero nada especial. Por el precio es aceptable.",
        "Increíble calidad, superó todas mis expectativas. Lo volvería a comprar sin duda.",
        "Pésimo producto, no hace lo que promete. Una pérdida de dinero total.",
        "Normal, ni bueno ni malo. Hace lo básico que necesito.",
    ]
    
    print("\n" + "="*50)
    print("EJEMPLOS DE PREDICCIÓN")
    print("="*50)
    
    predictions = predict_batch(test_reviews, classifier)
    
    for pred in predictions:
        emoji = {"POSITIVO": "😊", "NEUTRAL": "😐", "NEGATIVO": "😞"}[pred["sentimiento"]]
        print(f"\n{emoji} {pred['sentimiento']} ({pred['confianza']})")
        print(f"   \"{pred['texto']}\"")
    
    # Modo interactivo
    interactive_mode(classifier)


if __name__ == "__main__":
    main()

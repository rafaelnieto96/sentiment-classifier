"""
Script para generar datos de entrenamiento de ejemplo.
En producción, reemplaza esto con scraping real de Amazon/Google Play.
"""
import pandas as pd
import random

# Plantillas de reseñas por sentimiento
NEGATIVE_TEMPLATES = [
    "Muy decepcionado con este producto. {problema}. No lo recomiendo.",
    "Pésima calidad. {problema}. Una pérdida de dinero total.",
    "No compren esto. {problema}. Muy malo.",
    "Terrible experiencia. {problema}. Devuelto inmediatamente.",
    "El peor producto que he comprado. {problema}.",
    "Basura total. {problema}. Cero estrellas si pudiera.",
    "Una estafa. {problema}. No funciona como se anuncia.",
    "Horrible. {problema}. Muy arrepentido de la compra.",
]

NEUTRAL_TEMPLATES = [
    "Producto normal. {caracteristica}. Cumple su función básica.",
    "Ni bueno ni malo. {caracteristica}. Por el precio está bien.",
    "Regular. {caracteristica}. Esperaba algo mejor.",
    "Está bien para lo que es. {caracteristica}. Nada especial.",
    "Aceptable. {caracteristica}. No me quejo pero tampoco lo recomiendo.",
    "Cumple. {caracteristica}. Sin más.",
]

POSITIVE_TEMPLATES = [
    "Excelente producto. {beneficio}. Muy recomendado.",
    "Increíble calidad. {beneficio}. Superó mis expectativas.",
    "Lo mejor que he comprado. {beneficio}. 100% satisfecho.",
    "Fantástico. {beneficio}. Vale cada euro.",
    "Muy contento con la compra. {beneficio}. Lo volvería a comprar.",
    "Genial. {beneficio}. Justo lo que necesitaba.",
    "Perfecto. {beneficio}. Llegó antes de tiempo.",
    "Maravilloso producto. {beneficio}. Calidad premium.",
]

PROBLEMAS = [
    "Se rompió a la semana",
    "No funciona correctamente",
    "Llegó dañado",
    "Materiales de mala calidad",
    "No es como en las fotos",
    "Tarda mucho en cargar",
    "Se calienta demasiado",
    "El acabado es horrible",
    "No hace lo que promete",
    "Se desconfigura solo",
]

CARACTERISTICAS = [
    "El diseño es correcto",
    "Funciona como se espera",
    "La batería dura lo justo",
    "Es algo básico",
    "Tiene algunas funciones útiles",
    "El tamaño es adecuado",
]

BENEFICIOS = [
    "Funciona de maravilla",
    "La calidad es impresionante",
    "Muy fácil de usar",
    "Diseño elegante y práctico",
    "Rendimiento excepcional",
    "Durabilidad garantizada",
    "Relación calidad-precio inmejorable",
    "Muy intuitivo",
]


def generate_review(sentiment: int) -> str:
    """Genera una reseña según el sentimiento (0=neg, 1=neu, 2=pos)"""
    if sentiment == 0:
        template = random.choice(NEGATIVE_TEMPLATES)
        return template.format(problema=random.choice(PROBLEMAS))
    elif sentiment == 1:
        template = random.choice(NEUTRAL_TEMPLATES)
        return template.format(caracteristica=random.choice(CARACTERISTICAS))
    else:
        template = random.choice(POSITIVE_TEMPLATES)
        return template.format(beneficio=random.choice(BENEFICIOS))


def generate_dataset(n_samples: int = 1500) -> pd.DataFrame:
    """
    Genera un dataset balanceado de reseñas.
    
    Args:
        n_samples: Número total de muestras (se divide entre 3 clases)
    
    Returns:
        DataFrame con columnas 'text' y 'label'
    """
    samples_per_class = n_samples // 3
    
    data = []
    
    # Generar reseñas negativas (label=0)
    for _ in range(samples_per_class):
        data.append({
            "text": generate_review(0),
            "label": 0
        })
    
    # Generar reseñas neutrales (label=1)
    for _ in range(samples_per_class):
        data.append({
            "text": generate_review(1),
            "label": 1
        })
    
    # Generar reseñas positivas (label=2)
    for _ in range(samples_per_class):
        data.append({
            "text": generate_review(2),
            "label": 2
        })
    
    df = pd.DataFrame(data)
    # Mezclar el dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df


if __name__ == "__main__":
    print("Generando dataset de entrenamiento...")
    df = generate_dataset(1500)
    
    # Guardar dataset
    df.to_csv("data/train_data.csv", index=False)
    print(f"Dataset guardado en data/train_data.csv")
    print(f"Total de muestras: {len(df)}")
    print(f"\nDistribución de clases:")
    print(df['label'].value_counts().sort_index())
    print("\nEjemplos por clase:")
    for label in [0, 1, 2]:
        sentiment = ["NEGATIVO", "NEUTRAL", "POSITIVO"][label]
        example = df[df['label'] == label].iloc[0]['text']
        print(f"\n{sentiment}:")
        print(f"  {example}")

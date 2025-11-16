"""
Script para scrapear reseñas reales de Amazon España.
NOTA: Usa con responsabilidad y respeta los términos de servicio.
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "es-ES,es;q=0.9",
}


def stars_to_label(stars: int) -> int:
    """Convierte estrellas a etiqueta de sentimiento."""
    if stars <= 2:
        return 0  # Negativo
    elif stars == 3:
        return 1  # Neutral
    else:
        return 2  # Positivo


def scrape_amazon_reviews(product_id: str, max_pages: int = 10) -> list:
    """
    Scrapea reseñas de un producto de Amazon España.
    
    Args:
        product_id: ASIN del producto (ej: "B08N5WRWNW")
        max_pages: Número máximo de páginas a scrapear
    
    Returns:
        Lista de diccionarios con 'text' y 'label'
    """
    reviews = []
    base_url = f"https://www.amazon.es/product-reviews/{product_id}"
    
    for page in range(1, max_pages + 1):
        print(f"Scrapeando página {page}...")
        
        url = f"{base_url}?pageNumber={page}"
        
        try:
            response = requests.get(url, headers=HEADERS, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, "html.parser")
            
            # Buscar contenedores de reseñas
            review_divs = soup.find_all("div", {"data-hook": "review"})
            
            if not review_divs:
                print(f"No se encontraron más reseñas en página {page}")
                break
            
            for review_div in review_divs:
                # Extraer estrellas
                star_element = review_div.find("i", {"data-hook": "review-star-rating"})
                if not star_element:
                    continue
                
                star_text = star_element.get_text()
                stars = int(float(star_text.split()[0].replace(",", ".")))
                
                # Extraer texto de la reseña
                text_element = review_div.find("span", {"data-hook": "review-body"})
                if not text_element:
                    continue
                
                review_text = text_element.get_text().strip()
                
                # Filtrar reseñas muy cortas
                if len(review_text) < 20:
                    continue
                
                reviews.append({
                    "text": review_text,
                    "label": stars_to_label(stars),
                    "stars": stars
                })
            
            # Esperar entre requests para no sobrecargar
            time.sleep(random.uniform(1, 3))
            
        except requests.RequestException as e:
            print(f"Error en página {page}: {e}")
            continue
    
    return reviews


def scrape_multiple_products(product_ids: list, pages_per_product: int = 5) -> pd.DataFrame:
    """
    Scrapea reseñas de múltiples productos.
    
    Args:
        product_ids: Lista de ASINs
        pages_per_product: Páginas a scrapear por producto
    
    Returns:
        DataFrame con todas las reseñas
    """
    all_reviews = []
    
    for i, product_id in enumerate(product_ids, 1):
        print(f"\n[{i}/{len(product_ids)}] Producto: {product_id}")
        reviews = scrape_amazon_reviews(product_id, pages_per_product)
        all_reviews.extend(reviews)
        print(f"  Reseñas obtenidas: {len(reviews)}")
        
        # Esperar entre productos
        if i < len(product_ids):
            time.sleep(random.uniform(2, 5))
    
    df = pd.DataFrame(all_reviews)
    
    if "stars" in df.columns:
        df = df.drop(columns=["stars"])
    
    return df


def main():
    """
    Ejemplo de uso: scrapear productos populares de Amazon España.
    
    IMPORTANTE: Reemplaza estos ASINs con productos reales que quieras analizar.
    Puedes encontrar el ASIN en la URL del producto (después de /dp/).
    """
    
    # ASINs de ejemplo (reemplazar con productos reales)
    # Estos son solo ejemplos, puede que no funcionen
    example_products = [
        "B08N5WRWNW",  # Ejemplo 1
        "B09B8V1LZ3",  # Ejemplo 2
        "B07PJV3JPR",  # Ejemplo 3
    ]
    
    print("="*50)
    print("SCRAPER DE RESEÑAS DE AMAZON")
    print("="*50)
    print("\nNOTA: Este script es solo para fines educativos.")
    print("Respeta los términos de servicio de Amazon.\n")
    
    # Scrapear productos
    df = scrape_multiple_products(example_products, pages_per_product=3)
    
    if len(df) > 0:
        # Guardar datos
        output_path = "data/amazon_reviews.csv"
        df.to_csv(output_path, index=False)
        
        print(f"\n{'='*50}")
        print(f"RESUMEN")
        print(f"{'='*50}")
        print(f"Total reseñas scrapeadas: {len(df)}")
        print(f"\nDistribución de sentimientos:")
        for label, name in [(0, "Negativo"), (1, "Neutral"), (2, "Positivo")]:
            count = len(df[df['label'] == label])
            print(f"  {name}: {count} ({count/len(df)*100:.1f}%)")
        
        print(f"\nDatos guardados en: {output_path}")
        print("Ahora puedes usar este CSV para entrenar el modelo.")
    else:
        print("\nNo se pudieron obtener reseñas. Revisa los ASINs.")


if __name__ == "__main__":
    main()

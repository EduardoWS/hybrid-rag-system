import hashlib
import os
import fitz  # PyMuPDF
from typing import Optional
from src.logger import logger

def calcular_hash_arquivo(caminho_arquivo: str) -> str:
    """
    Calcula o hash SHA-256 de um arquivo para garantir a idempotência (cache).
    """
    sha256_hash = hashlib.sha256()
    with open(caminho_arquivo, "rb") as f:
        # Lê em blocos de 4K para não estourar a memória em arquivos grandes
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def ler_pdf(caminho_arquivo: str) -> list[str]:
    """
    Lê o PDF e retorna uma lista onde cada item é o texto de uma página.
    Escolha do PyMuPDF (fitz) pela velocidade.
    """
    if not os.path.exists(caminho_arquivo):
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho_arquivo}")

    doc = fitz.open(caminho_arquivo)
    paginas = []
    
    # Extrai o texto de cada página preservando a quebra de página (importante para o contexto depois)
    for pagina in doc:
        texto = pagina.get_text()
        paginas.append(texto)
        
    logger.info(f"PDF carregado com sucesso: {len(paginas)} páginas extraídas.")
    return paginas

if __name__ == "__main__":
    logger.info("Módulo de ingestão pronto.")

import os
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient, models
from langchain_huggingface import HuggingFaceEmbeddings
from src.logger import logger

# Configurações do Modelo
# Escolha do Legal-BERTimbau para entender "juridiquês"
MODELO_DENSO = "rufimelo/Legal-BERTimbau-sts-large"
MODELO_ESPARSO = "Qdrant/bm25"
CAMINHO_DB = "./qdrant_db"  # O banco será salvo numa pasta local

def obter_embeddings():
    """
    Carrega o modelo de embedding denso (Legal-BERT).
    """
    logger.info(f"Carregando modelo denso: {MODELO_DENSO}...")
    embeddings = HuggingFaceEmbeddings(model_name=MODELO_DENSO)
    return embeddings

def obter_embeddings_esparsos():
    """
    Carrega o modelo de embedding esparso (BM25) para busca por palavras-chave.
    """
    logger.info(f"Carregando modelo esparso: {MODELO_ESPARSO}...")
    sparse_embeddings = FastEmbedSparse(model_name=MODELO_ESPARSO)
    return sparse_embeddings

def setup_vector_store(collection_name: str):
    """
    Configura e retorna a instância do Vector Store (Qdrant) com suporte Híbrido.
    """
    
    # 1. Inicializa o cliente Qdrant localmente (em disco)
    client = QdrantClient(path=CAMINHO_DB)
    
    # 2. Verifica se a coleção existe. Se não, cria com a configuração Híbrida.
    if not client.collection_exists(collection_name):
        logger.info(f"Criando coleção '{collection_name}' com suporte Híbrido...")
        
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                # Vetor Denso (Semântico)
                "dense": models.VectorParams(
                    size=1024,  # Tamanho do vetor do Legal-BERT-large 
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                # Vetor Esparso (Palavras-chave/BM25)
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(
                        on_disk=False, 
                    )
                )
            },
        )
    
    # 3. Retorna o objeto do LangChain conectado ao Qdrant
    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=obter_embeddings(), # Modelo Denso
        sparse_embedding=obter_embeddings_esparsos(), # Modelo Esparso
        retrieval_mode=RetrievalMode.HYBRID, # Ativa a fusão RRF (Híbrida)
        vector_name="dense",
        sparse_vector_name="sparse"
    )

if __name__ == "__main__":
    # Teste rápido de inicialização
    try:
        store = setup_vector_store("teste_configuracao")
        logger.info("Vector Store configurado com sucesso!")
    except Exception as e:
        logger.error(f"Erro na configuração: {e}")
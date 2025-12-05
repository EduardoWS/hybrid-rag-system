from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.documents import Document

from src.ingestor import ler_pdf, calcular_hash_arquivo
from src.vector_db import setup_vector_store
from src.logger import logger

def configurar_retriever(caminho_pdf: str):
    """
    Configura o pipeline completo de RAG:
    1. Calcula Hash (Cache)
    2. Carrega PDF
    3. Configura estratégia Pai/Filho
    4. Indexa os dados (se necessário)
    """
    
    # 1. Identificação única do arquivo (Hash)
    file_hash = calcular_hash_arquivo(caminho_pdf)
    collection_name = f"doc_{file_hash}" # Nome da coleção no Qdrant será o hash
    
    logger.info(f"Processando documento. Hash: {file_hash}")
    
    # 2. Conecta ao Banco Vetorial (Qdrant)
    vectorstore = setup_vector_store(collection_name)
    
    # 3. Configura o armazenamento dos Documentos Pais (em memória para rapidez)
    # Nota: Em um sistema de produção real, usaríamos Redis ou Banco SQL aqui.
    store = InMemoryStore()
    
    # 4. Estratégia de Chunking (Divisão)
    # Splitter para os "Filhos" (pedaços pequenos para busca vetorial)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    # 5. Configura o ParentDocumentRetriever
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        search_kwargs={"k": 300} # Obriga a trazer 300 páginas de contexto.
        # Não precisamos de parent_splitter pois nossos "pais" já são as páginas inteiras
    )
    
    # --- Lógica de Ingestão ---
    # Verifica se já existem vetores no banco para não refazer o trabalho pesado
    # O QdrantClient é acessível via vectorstore.client
    client = vectorstore.client
    
    # Checa se a coleção existe e tem pontos
    existe_dados = False
    try:
        count = client.count(collection_name=collection_name).count
        if count > 0:
            existe_dados = True
            logger.info(f"Cache detectado! {count} vetores já existem no Qdrant.")
    except:
        pass
    
    logger.info("Carregando e indexando PDF...")
    textos_paginas = ler_pdf(caminho_pdf)
    
    # Converte strings em objetos Document do LangChain
    docs = [Document(page_content=texto, metadata={"pagina": i+1}) for i, texto in enumerate(textos_paginas)]

    if existe_dados:
        # Se os vetores já estão no disco (Qdrant), não precisamos chamar retriever.add_documents 
        # porque isso gastaria dinheiro/tempo recriando embeddings.
        # Porém, precisamos popular o InMemoryStore (RAM) que está vazio.
        # (Em produção usaríamos um RedisStore persistente para evitar isso)
        pass
    
    # Adiciona documentos ao retriever (isso gera os filhos e vetores automaticamente)
    retriever.add_documents(docs, ids=None)
    logger.info(f"Sucesso! {len(docs)} páginas indexadas.")
        
    return retriever

if __name__ == "__main__":
    # Teste unitário
    PDF_TESTE = "datas\\CRA - CRA022002XM_Termo de securitização_2022-03-22.pdf" 
    
    import os
    if os.path.exists(PDF_TESTE):
        retriever = configurar_retriever(PDF_TESTE)
        
        # Teste de busca simples
        resultado = retriever.invoke("Quem é o devedor?")
        logger.info(f"Busca Teste: Encontrou {len(resultado)} documentos pais relevantes.")
        if resultado:
            logger.info(f"Trecho do primeiro resultado: {resultado[0].page_content[:200]}...")
            logger.info(f"Trecho do segundo resultado: {resultado[1].page_content[:200]}...")
            logger.info(f"Trecho do terceiro resultado: {resultado[2].page_content[:200]}...")
            logger.info(f"Trecho do quarto resultado: {resultado[3].page_content[:200]}...")
    else:
        logger.warning(f"Coloque um arquivo '{PDF_TESTE}' na raiz para testar.")

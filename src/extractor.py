import os
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import Optional
from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document

from src.processor import configurar_retriever
from src.logger import logger

#LLM_NAME = "llama-3.3-70b-versatile"
LLM_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"

# --- 1. Modelos de Dados Específicos para cada Passo ---

class Passo1_Nome(BaseModel):
    nome_devedor: Optional[str] = Field(default=None, description="Nome exato da empresa Devedora. NÃO é a Securitizadora.")

class Passo2_CNPJ(BaseModel):
    cnpj_devedor: Optional[str] = Field(default=None, description="CNPJ da empresa identificada.")

class Passo3_Data(BaseModel):
    data_emissao: Optional[str] = Field(default=None, description="A Data de Emissão dos Certificados.")

class ResultadoFinal(BaseModel):
    nome_devedor: Optional[str]
    cnpj_devedor: Optional[str]
    data_emissao: Optional[str]

# --- 2. Função de Reranking Otimizada ---
def buscar_e_filtrar(retriever, ranker, query_focada: str, top_k: int = 5) -> list:
    """
    Realiza o ciclo Busca -> Rerank -> Top K para UMA pergunta específica.
    """
    logger.info(f"   > Query: '{query_focada}'")
    
    # 1. Busca Larga (Retrieval)
    docs_iniciais = retriever.invoke(query_focada)
    if not docs_iniciais:
        return []

    # 2. Preparação para FlashRank
    passages = [
        {"id": str(i), "text": d.page_content, "meta": d.metadata} 
        for i, d in enumerate(docs_iniciais)
    ]
    
    # 3. Reranking
    rerank_request = RerankRequest(query=query_focada, passages=passages)
    results = ranker.rerank(rerank_request)
    
    # 4. Seleção dos Top K
    melhores_docs = []
    logger.info(f"Top {top_k} encontrados (Score máx: {results[0]['score']:.4f})")
    
    for res in results[:top_k]:
        pagina = res['meta'].get('pagina', '?')
        logger.info(f"   -> Página selecionada: {pagina} (Score: {res['score']:.4f})")

        melhores_docs.append(Document(page_content=res["text"], metadata=res["meta"]))
        
    return melhores_docs

# --- 3. Extração Principal ---
def extrair_informacoes(caminho_pdf: str):
    logger.info(f"--- INICIANDO PROCESSO DE 3 PASSOS: {os.path.basename(caminho_pdf)} ---")
    
    # Inicializa componentes
    retriever = configurar_retriever(caminho_pdf)
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./cache_ranker")

    # Inicializa o LLM
    llm = ChatGroq(model=LLM_NAME, temperature=0)

    # =========================================================================
    # PASSO 1: IDENTIFICAR O NOME DA DEVEDORA
    # =========================================================================
    logger.info(">>> [1/3] Identificando NOME da Devedora...")
    
    queries_p1 = [
        'Definição de "Devedora", "Emitente" ou "Companhia" no glossário.',
        'Preâmbulo: "Celebrado entre a Securitizadora e" significa a',
    ]
    
    docs_p1 = []
    ids_p1 = set()

    for query in queries_p1:
        docs = buscar_e_filtrar(retriever, ranker, query, top_k=7)
        
        for doc in docs:
            pag_id = doc.metadata.get('pagina')
            
            if pag_id not in ids_p1:
                docs_p1.append(doc)
                ids_p1.add(pag_id)
    
    logger.info(f"Contexto consolidado: {len(docs_p1)} páginas únicas selecionadas.")
    
    # Ordena as páginas pelo número (ajuda o LLM a ler em ordem cronológica)
    docs_p1.sort(key=lambda x: x.metadata.get('pagina', 0))
    contexto_p1 = "\n----------------\n".join(
        [f"[Página {d.metadata.get('pagina')}]\n{d.page_content}" for d in docs_p1]
    )

    prompt_p1 = f"""
    Você é um extrator de dados jurídicos especialista em Mercado de Capitais (CRI/CRA).
    Analise o contexto abaixo retirado de um Termo de Securitização.
    
    REGRAS DE OURO (ANTI-ALUCINAÇÃO):
    1. IDENTIFICAÇÃO DA DEVEDORA:
       - A Devedora é a empresa que deve pagar o crédito (lastro).
       - NÃO confunda com a "Securitizadora" (Ex: Virgo, True, Isec, Habitasec) que emite o título.
       - NÃO confunda com o "Agente Fiduciário".
       - Busque no "Preâmbulo" (início) ou na seção "Definições" por termos como: '"Devedora": Significa [Nome]...'.
    
    Se a informação não estiver explícita no texto, retorne null.

    Contexto:
    {contexto_p1}
    """

    res_nome = llm.with_structured_output(Passo1_Nome).invoke(prompt_p1)
    
    if not res_nome or not res_nome.nome_devedor:
        logger.error("Falha no Passo 1: Não foi possível identificar o nome da Devedora.")
        return None
        
    nome_alvo = res_nome.nome_devedor
    logger.info(f"✓ Devedora Identificada: {nome_alvo}")

    # =========================================================================
    # PASSO 2: IDENTIFICAR O CNPJ (Focado no Nome)
    # =========================================================================
    logger.info(f">>> [2/3] Identificando CNPJ de '{nome_alvo}'...")

    # Usamos o nome descoberto na query!
    queries_p2 = [
        f'Qual o CNPJ da {nome_alvo}? "inscrita no CNPJ sob o nº"',
        f'Qualificação completa da {nome_alvo} sede e cnpj',
        f'"{nome_alvo}" CNPJ' # Keyword search agressiva
    ]

    docs_p2 = []
    ids_p2 = set()
    
    for q in queries_p2:
        # Top_k alto aqui porque CNPJ é difícil
        docs = buscar_e_filtrar(retriever, ranker, q, top_k=6) 
        for d in docs:
            if d.metadata.get('pagina') not in ids_p2:
                docs_p2.append(d)
                ids_p2.add(d.metadata.get('pagina'))
    
    # Se não achou nada novo, usa o contexto do passo 1 (fallback)
    if not docs_p2:
        logger.warning("Passo 2 não retornou docs novos. Usando contexto do Passo 1.")
        docs_p2 = docs_p1
    
    docs_p2.sort(key=lambda x: x.metadata.get('pagina', 0))
    contexto_p2 = "\n----------------\n".join(
        [f"[Página {d.metadata.get('pagina')}]\n{d.page_content}" for d in docs_p2]
    )

    prompt_p2 = f"""
    Você deve encontrar o CNPJ da empresa: {nome_alvo}.
    Você é um extrator de dados jurídicos especialista em Mercado de Capitais (CRI/CRA).
    Analise o contexto abaixo retirado de um Termo de Securitização.
    
    REGRAS CRÍTICAS:
    1. Extraia APENAS o CNPJ que estiver explicitamente vinculado ao nome "{nome_alvo}".
    2. IGNORE CNPJs de outras empresas (Securitizadora, Banco, Agente Fiduciário).
    
    Contexto:
    {contexto_p2}
    """

    res_p2 = llm.with_structured_output(Passo2_CNPJ).invoke(prompt_p2)
    cnpj_final = res_p2.cnpj_devedor if res_p2 else None
    
    logger.info(f"✓ CNPJ Encontrado: {cnpj_final}")

    # =========================================================================
    # PASSO 3: IDENTIFICAR A DATA DE EMISSÃO (Focado na Data)
    # =========================================================================
    logger.info(">>> [3/3] Buscando DATA DE EMISSÃO...")
    
    queries_p3 = [
        'Definição de "Data de Emissão" no glossário (Cláusula 1).',
        '"Data de Emissão": Significa...',
        'A Data de Emissão dos CRA/CRI será...',
        'Características da Oferta: Data de Emissão'
    ]
    
    docs_p3 = []
    ids_p3 = set()
    
    for q in queries_p3:
        docs = buscar_e_filtrar(retriever, ranker, q, top_k=5) 
        for d in docs:
            if d.metadata.get('pagina') not in ids_p3:
                docs_p3.append(d)
                ids_p3.add(d.metadata.get('pagina'))
    
    # Se não achou nada novo, usa o contexto do passo 1 (fallback)
    if not docs_p3:
        logger.warning("Passo 3 não retornou docs novos. Usando contexto do Passo 1.")
        docs_p3 = docs_p1
    
    docs_p3.sort(key=lambda x: x.metadata.get('pagina', 0))
    contexto_p3 = "\n----------------\n".join(
        [f"[Página {d.metadata.get('pagina')}]\n{d.page_content}" for d in docs_p3]
    )
    

    prompt_data = f"""
    Identifique a "Data de Emissão" dos títulos (CRA/CRI/Certificados).
    
    REGRAS CRÍTICAS DE DATA:
    1. Busque pela definição formal: '"Data de Emissão": Significa...'.
    2. NÃO confunda com a "Data de Assinatura" do contrato (que geralmente está no final ou no preâmbulo).
    3. Se houver uma data definida como "Data de Emissão" no Glossário ou nas Características da Oferta, use essa.
    4. Se o texto disser "A Data de Emissão será [DATA]", use essa.

    Se a informação não estiver explícita no texto, retorne null.
    
    Contexto:
    {contexto_p3}
    """
    res_data = llm.with_structured_output(Passo3_Data).invoke(prompt_data)
    data_final = res_data.data_emissao if res_data else None
    logger.info(f"✓ Data Encontrada: {data_final}")
    
    # =========================================================================
    # CONSOLIDAÇÃO
    # =========================================================================
    return ResultadoFinal(
        nome_devedor=nome_alvo,
        cnpj_devedor=cnpj_final,
        data_emissao=data_final
    )

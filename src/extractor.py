import os
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import Optional
from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document

from src.processor import configurar_retriever
from src.logger import logger

# --- 1. Esquema de Dados ---
class DadosSecuritizacao(BaseModel):
    nome_devedor: Optional[str] = Field(default=None, description="Nome da Devedora (empresa do lastro, não a securitizadora)")
    cnpj_devedor: Optional[str] = Field(default=None, description="CNPJ da Devedora")
    data_emissao: Optional[str] = Field(default=None, description="Data de Emissão dos Certificados")

# --- 2. Função de Reranking Otimizada ---
def buscar_e_filtrar(retriever, ranker, query_focada: str, top_k: int = 4) -> list:
    """
    Realiza o ciclo Busca -> Rerank -> Top K para UMA pergunta específica.
    """
    logger.info(f"Buscando foco: '{query_focada[:30]}...'")
    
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
    logger.info(f"Processando: {os.path.basename(caminho_pdf)}")
    
    # Inicializa componentes
    retriever = configurar_retriever(caminho_pdf)
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./cache_ranker")
    
    # --- ESTRATÉGIA MULTI-STEP ---
    # 3 missões de busca específicas
    # As queries focam na estrutura padrão de contratos (Preâmbulo e Definições)
    queries = {
        # Foca em encontrar quem é quem. Termos como "Celebrado entre" pegam o preâmbulo.
        "definicao_partes": 'Quem é a "Devedora"? Definição de "Devedora", "Emitente" ou "Companhia". "Celebrado entre a Securitizadora e".',
        
        # Foca na qualificação jurídica (CNPJ e Sede)
        "anexo_lastro": 'Anexo I. Quem é a "Devedora"? Definição de "Devedora", "Emitente" ou "Companhia". "Celebrado entre a Securitizadora e". inscrita no CNPJ/ME sob o n',
        
        # Foca na data
        "data_emissao": 'Definição de "Data de Emissão". "Data de Emissão dos CRA". "Data de Emissão dos CRI".'
    }
    
    todos_docs = []
    ids_processados = set() # Para evitar duplicatas (ex: página que tem CNPJ e Nome juntos)
    
    logger.info("Iniciando Buscas Especializadas...")
    
    for tipo, query in queries.items():
        # Busca 4 melhores páginas para cada tópico
        docs_focados = buscar_e_filtrar(retriever, ranker, query, top_k=4)
        
        for doc in docs_focados:
            # Cria um ID único baseado no número da página para não repetir
            pag_id = doc.metadata.get('pagina')
            
            if pag_id not in ids_processados:
                todos_docs.append(doc)
                ids_processados.add(pag_id)
    
    logger.info(f"Contexto consolidado: {len(todos_docs)} páginas únicas selecionadas.")
    
    # Ordena as páginas pelo número (ajuda o LLM a ler em ordem cronológica)
    todos_docs.sort(key=lambda x: x.metadata.get('pagina', 0))

    # Monta o contexto final
    contexto = "\n----------------\n".join(
        [f"[Página {d.metadata.get('pagina')}]\n{d.page_content}" for d in todos_docs]
    )
    
    # --- CHAMADA AO LLM ---
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    llm_estruturado = llm.with_structured_output(DadosSecuritizacao)
    
    prompt = f"""
    Você é um extrator de dados jurídicos especialista em Mercado de Capitais (CRI/CRA).
    Analise o contexto abaixo retirado de um Termo de Securitização.
    
    Extraia EXATAMENTE os dados solicitados no esquema JSON.
    
    REGRAS DE OURO (ANTI-ALUCINAÇÃO):
    1. IDENTIFICAÇÃO DA DEVEDORA:
       - A Devedora é a empresa que deve pagar o crédito (lastro).
       - NÃO confunda com a "Securitizadora" (Ex: Virgo, True, Isec, Habitasec) que emite o título.
       - NÃO confunda com o "Agente Fiduciário".
       - Busque no "Preâmbulo" (início) ou na seção "Definições" por termos como: '"Devedora": Significa [Nome]...'.
    
    2. VÍNCULO DO CNPJ:
       - Vá direto para a seção "Definições" ou "Anexo I" se existir.
       - O CNPJ extraído DEVE estar explicitamente escrito ao lado ou na qualificação da empresa identificada como Devedora.
       - Se houver múltiplos CNPJs na página, verifique qual pertence à "Devedora" ou "Companhia".
       - NÃO assuma CNPJs de outras partes (Coordenador, Banco, etc).
    
    3. DATA DE EMISSÃO:
       - Priorize a "Data de Emissão" definida especificamente para os Certificados (CRI/CRA).
    
    Se a informação não estiver explícita no texto, retorne null.
    
    CONTEXTO DO DOCUMENTO:
    {contexto}
    """
    
    logger.info("Processando com Llama 3.3...")
    try:
        resultado = llm_estruturado.invoke(prompt)
        return resultado
    except Exception as e:
        logger.error(f"Erro no LLM: {e}")
        return None

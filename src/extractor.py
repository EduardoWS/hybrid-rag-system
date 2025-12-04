import os
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import Optional
from flashrank import Ranker, RerankRequest

# módulos
from src.processor import configurar_retriever

# --- 1. Definição do Esquema de Dados (Pydantic) ---
# Isso funciona como um "molde". O LLM é obrigado a preencher isso.
class DadosSecuritizacao(BaseModel):
    nome_devedor: Optional[str] = Field(
        default=None, 
        description="Nome legal completo da entidade Devedora (ex: Empresa X Ltda). Não confunda com Securitizadora ou Agente Fiduciário."
    )
    cnpj_devedor: Optional[str] = Field(
        default=None, 
        description="CNPJ da entidade Devedora no formato XX.XXX.XXX/XXXX-XX. Procure especificamente na seção de 'Definições' ou qualificação das partes."
    )
    data_emissao: Optional[str] = Field(
        default=None, 
        description="Data de emissão (ou 'Data da Emissão') do certificado (CRI/CRA). Procure na seção de 'Definições' ou no cabeçalho/fechamento."
    )

# Reranking
def reordenar_documentos(query: str, docs: list) -> list:
    print(f"\n\nIniciando Reranking com FlashRank para {len(docs)} documentos...")
    
    # Inicializar o Ranker (modelo Nano, super leve)
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./cache_ranker")
    
    # Preparar o formato para o FlashRank
    passages = [
        {"id": str(i), "text": d.page_content, "meta": d.metadata} 
        for i, d in enumerate(docs)
    ]
    
    # Executar o rerank
    rerank_request = RerankRequest(query=query, passages=passages)
    results = ranker.rerank(rerank_request)
    
    # Reconstruir a lista de documentos ordenados
    top_docs = []
    print("\n\nTop 10 Documentos mais relevantes após Rerank:")
    for i, res in enumerate(results[:10]):
        meta = res["meta"]
        score = res['score']
        texto_preview = res['text'][:200].replace('\n', ' ') # Pega só o começo pra não poluir
        
        print(f"\n\n{i+1}. Página {meta.get('pagina')} (Score: {score:.4f})")
        print(f"   Trecho: \"{texto_preview}...\"")
        print("-" * 20)
        
        # Recriamos o objeto Document mantendo o metadata original
        from langchain_core.documents import Document
        top_docs.append(Document(page_content=res["text"], metadata=meta))
        
    return top_docs

# --- 2. Função Principal de Extração ---
def extrair_informacoes(caminho_pdf: str):
    print(f"\n\n--- Iniciando extração para: {os.path.basename(caminho_pdf)} ---")
    
    # A. Configura o Retriever (já com cache!)
    retriever = configurar_retriever(caminho_pdf)
    
    # B. Busca os documentos relevantes
    # Forçamos a busca por termos chave que aparecem no glossário (como "Significa" e "inscrita")
    query = """
    Seção de Definições: "Devedora" significa...
    "Data de Emissão" significa...
    Qual o CNPJ/ME sob o nº?
    Devedora inscrita no CNPJ.
    """
    print(f"\n\nBuscando documentos relevantes para: '{query}'...")
    
    docs_iniciais = retriever.invoke(query)
    
    # Se não achou nada, aborta
    if not docs_iniciais:
        print("\n\nNenhum documento relevante encontrado.")
        return None
    
    # --- APLICANDO O RERANK ---
    docs_filtrados = reordenar_documentos(query, docs_iniciais)
        
    print(f"\n\nEncontrados {len(docs_filtrados)} documentos refinados. Enviando para o LLM...")

    # C. Prepara o Contexto (Junta o texto das páginas encontradas)
    # Inserido o número da página para ajudar na rastreabilidade se precisar debugar
    contexto = "\n\n".join([f"[Página {d.metadata.get('pagina')}]\n{d.page_content}" for d in docs_filtrados])
    
    # D. Inicializa o LLM (Groq - Llama 3.3)
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0, # Temperatura 0 para máxima precisão e zero criatividade
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    # E. Configura a Saída Estruturada (A mágica do Pydantic!)
    llm_estruturado = llm.with_structured_output(DadosSecuritizacao)
    
    # F. Prompt Final
    prompt = f"""
    Você é um extrator de dados jurídicos especialista em Mercado de Capitais (CRI/CRA).
    Analise o contexto abaixo retirado de um Termo de Securitização.
    
    Extraia EXATAMENTE os dados solicitados no esquema JSON.
    Se não encontrar uma informação com certeza absoluta, retorne null (None).
    
    ATENÇÃO:
    - O Devedor NÃO é a Securitizadora (ex: Virgo, True, Isec).
    - O Devedor NÃO é o Agente Fiduciário.
    - O Devedor geralmente é chamado de "Devedora", "Companhia" ou "Emitente" (no caso de debêntures subjacentes).
    - Busque o CNPJ na cláusula de "Definições" onde diz '"Devedora": Significa...'.
    - Se achar datas conflitantes, priorize a "Data de Emissão" ou  "Data da Emissão" etc... definida no glossário.
    
    CONTEXTO DO DOCUMENTO:
    {contexto}
    """
    
    # G. Executa
    print("\n\nProcessando com Llama 3.3...")
    resultado = llm_estruturado.invoke(prompt)
    
    return resultado

if __name__ == "__main__":
    # Carrega as variáveis de ambiente (.env)
    from dotenv import load_dotenv
    load_dotenv()
    
    # Teste Final
    PDF_TESTE = "datas\\CRI - 22E1325262_Termo de securitização_2022-07-18.pdf"
    
    if os.path.exists(PDF_TESTE):
        dados = extrair_informacoes(PDF_TESTE)
        print("\n\n" + "="*30)
        print("RESULTADO FINAL DA EXTRAÇÃO")
        print("="*30)
        # Imprime como JSON
        print(dados.model_dump_json(indent=2))
    else:
        print("Arquivo de teste não encontrado.")
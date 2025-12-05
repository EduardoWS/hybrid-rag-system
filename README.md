# Extrator de Dados de Securitização (RAG Híbrido)

Desenvolvi este projeto de **RAG (Retrieval-Augmented Generation) Híbrido** para extrair informações específicas de documentos jurídicos, especificamente **Termos de Securitização** (CRI/CRA).

O sistema utiliza técnicas avançadas de busca e processamento de linguagem natural para identificar e estruturar dados críticos como **Nome da Devedora**, **CNPJ da Devedora** e **Data de Emissão**.

## Visão Geral da Solução

Arquitetei a solução para lidar com a complexidade e o "juridiquês" dos documentos financeiros brasileiros. O pipeline de processamento segue as seguintes etapas:

1.  **Ingestão de Dados**: Leitura e processamento do PDF utilizando `PyMuPDF`.
2.  **Armazenamento Vetorial Híbrido (Qdrant)**:
    *   **Busca Semântica (Densa)**: Utiliza o modelo `rufimelo/Legal-BERTimbau-sts-large`, treinado especificamente em textos jurídicos brasileiros, para entender o contexto.
    *   **Busca por Palavras-Chave (Esparsa)**: Utiliza `BM25` para garantir que termos exatos (como números de CNPJ ou nomes próprios) não sejam perdidos.
3.  **Recuperação e Reranking**:
    *   Estratégia **Multi-Step Query**: Realiza buscas focadas para cada campo desejado (Devedor, CNPJ, Data).
    *   **FlashRank**: Refina os resultados da busca inicial utilizando o modelo `ms-marco-MiniLM-L-12-v2` para reordenar os trechos mais relevantes.
4.  **Extração com LLM**:
    *   Utiliza o modelo **Llama 4 Scout 17B** (via Groq) para analisar o contexto consolidado.
    *   Gera uma saída estruturada (JSON) garantida por validação `Pydantic`.

### Estratégia de Recuperação (Parent Document Retriever)

Uma das maiores dificuldades em RAG é o equilíbrio entre encontrar o trecho exato e fornecer contexto suficiente para a LLM. Utilizei o **Parent Document Retriever** para resolver isso:

*   **Indexação por Chunks Pequenos ("Filhos")**: O PDF é fragmentado em partes pequenas (400 caracteres) para otimizar a precisão da busca vetorial (match exato de termos).
*   **Recuperação de Páginas Inteiras ("Pais")**: Quando um chunk é encontrado, o sistema recupera e entrega para a LLM a **página inteira** de onde ele veio.

Isso garante que o modelo tenha acesso ao contexto completo (cláusulas vizinhas, títulos de seção), essencial para evitar interpretações erradas comuns em fragmentos curtos.

### Estratégia de Extração em 3 Etapas (Chain of Thought)

Para contornar as limitações de janela de contexto dos modelos gratuitos (e evitar alucinações comuns em textos longos), dividi a extração em um fluxo sequencial lógico. Em vez de pedir tudo de uma vez ("Quem é o devedor, o CNPJ e a data?"), o sistema realiza buscas cirúrgicas:

1.  **Passo 1: Identificação da Devedora**:
    *   O sistema busca primeiro apenas por definições de "Devedora" ou "Emitente".
    *   Isso isola o nome da empresa correta, evitando confusão com a Securitizadora ou o Agente Fiduciário.

2.  **Passo 2: CNPJ (Busca Contextualizada)**:
    *   Com o nome da Devedora em mãos (do Passo 1), o sistema faz uma nova busca vetorial específica: *"Qual o CNPJ da empresa [NOME_ENCONTRADO]?"*.
    *   Isso aumenta drasticamente a precisão, pois o retriever foca apenas nos trechos que mencionam aquela empresa específica.

3.  **Passo 3: Data de Emissão**:
    *   Realiza uma busca independente focada exclusivamente em termos como "Data de Emissão" e suas definições no glossário.

## Como Rodar o Projeto

Siga os passos abaixo para configurar e executar o ambiente localmente.

### Pré-requisitos

*   Python 3.10 ou superior.
*   Uma chave de API da **Groq** (Grátis).

### 1. Criação do Ambiente Virtual

Abra o terminal na pasta do projeto e execute:

```powershell
# Cria o ambiente virtual
python -m venv venv

# Ativa o ambiente virtual (Windows)
.\venv\Scripts\activate
```

### 2. Instalação das Dependências

Com o ambiente ativo, instale as bibliotecas necessárias:

```powershell
pip install -r requirements.txt
```

### 3. Configuração das Variáveis de Ambiente

Crie um arquivo chamado `.env` na raiz do projeto e adicione sua chave da Groq:

```env
GROQ_API_KEY=gsk_sua_chave_aqui_...
```

### 4. Executando o Extrator

Para rodar o extrator, utilize o script `main.py` passando o caminho do PDF que deseja analisar:

```powershell
python main.py --pdf "datas/seu_arquivo.pdf"
```

**Argumentos Opcionais:**
*   `--output`: Define o nome do arquivo JSON de saída (padrão: `resultado.json`).

Exemplo:
```powershell
python main.py --pdf "datas/exemplo.pdf" --output "meu_resultado.json"
```

## Estrutura do Projeto

*   `src/extractor.py`: Lógica principal de orquestração (Busca -> Rerank -> LLM).
*   `src/processor.py`: Configuração do Retriever (ParentDocumentRetriever) e indexação.
*   `src/vector_db.py`: Configuração do Qdrant e dos modelos de embedding (Legal-BERT + BM25).
*   `src/ingestor.py`: Processamento e chunking do PDF.
*   `main.py`: Ponto de entrada da CLI.
*   `requirements.txt`: Lista de dependências.


## TODO:

- [ ] Talvez seja interessante criar queries especificas para cada tipo de documento (CRI/CRA), isso pode melhorar a acurácia
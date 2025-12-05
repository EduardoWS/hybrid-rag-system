import argparse
import json
import os
import time
from dotenv import load_dotenv
from src.extractor import extrair_informacoes
from src.logger import logger

# Carrega variáveis de ambiente
load_dotenv()

def main():
    # 1. Configuração dos Argumentos da Linha de Comando
    parser = argparse.ArgumentParser(description="Extrator de Dados de Securitização (RAG Híbrido)")
    parser.add_argument("--pdf", required=True, help="Caminho para o arquivo PDF do termo de securitização")
    parser.add_argument("--output", default="resultado.json", help="Caminho para salvar o JSON de saída")
    
    args = parser.parse_args()
    
    # 2. Validação Básica
    if not os.path.exists(args.pdf):
        logger.error(f"O arquivo '{args.pdf}' não foi encontrado.")
        return

    logger.info("INICIANDO PIPELINE DE EXTRAÇÃO")
    logger.info(f"Arquivo: {args.pdf}")

    inicio = time.time()

    try:
        # 3. Chama a função Core (que criamos no src.extractor)
        resultado = extrair_informacoes(args.pdf)
        
        if resultado:
            # 4. Salva o resultado em arquivo
            dados_dict = resultado.model_dump() # Converte Pydantic para Dict
            
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(dados_dict, f, ensure_ascii=False, indent=2)
                
            tempo_total = time.time() - inicio
            
            logger.info(f"SUCESSO! Dados extraídos em {tempo_total:.2f} segundos.")
            logger.info(f"Resultado salvo em: {args.output}")
            logger.info("Conteúdo extraído:")
            # Log the JSON content line by line or as a block
            for line in json.dumps(dados_dict, ensure_ascii=False, indent=2).split('\n'):
                logger.info(line)
            
        else:
            logger.error("Falha: O sistema não conseguiu extrair as informações (retornou None).")

    except Exception as e:
        logger.critical(f"Erro Crítico durante a execução: {e}")
        import traceback
        logger.debug(traceback.format_exc())

if __name__ == "__main__":
    main()
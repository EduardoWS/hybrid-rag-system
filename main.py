import argparse
import json
import os
import time
from dotenv import load_dotenv
from src.extractor import extrair_informacoes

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
        print(f"\n\nErro: O arquivo '{args.pdf}' não foi encontrado.")
        return

    print("="*60)
    print(f"\n\nINICIANDO PIPELINE DE EXTRAÇÃO")
    print(f"\n\nArquivo: {args.pdf}")
    print("="*60)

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
            
            print("\n" + "="*60)
            print(f"\n\nSUCESSO! Dados extraídos em {tempo_total:.2f} segundos.")
            print(f"\n\nResultado salvo em: {args.output}")
            print("="*60)
            print("Conteúdo extraído:")
            print(json.dumps(dados_dict, ensure_ascii=False, indent=2))
            
        else:
            print("\n\nFalha: O sistema não conseguiu extrair as informações (retornou None).")

    except Exception as e:
        print(f"\n\nErro Crítico durante a execução: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
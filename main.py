import pandas as pd
import os
from pathlib import Path
from src.data_processor import extract_text_from_pdf
from src.causal_extractor import CausalExtractor
from src.reporter import generate_summary_report, save_relationships_to_csv, save_entities_to_csv
from src.network_builder import build_network_graph
from src.network_builder_pickle import create_trained_bayesian_network
from src.visualizer import visualize_network
from src.filters import filter_entities, filter_relationships
import networkx as nx  # Importando aqui para uso no debug

def process_pdfs_incrementally(corpus_folder, extractor):
    """
    Processa cada PDF individualmente para economizar memória.
    Retorna as relações e entidades agregadas.
    """
    corpus_path = Path(corpus_folder)
    pdf_files = list(corpus_path.glob('*.pdf'))
    
    all_relationships = []
    all_entities = set()
    
    total_pdfs = len(pdf_files)
    print(f"Encontrados {total_pdfs} PDFs para processar")
    
    for idx, pdf_path in enumerate(pdf_files, 1):
        print(f"\n[{idx}/{total_pdfs}] Processando: {pdf_path.name}")
        
        # Extrai texto do PDF individual
        text = extract_text_from_pdf(pdf_path)
        if not text:
            print(f"  ⚠ Nenhum texto extraído de {pdf_path.name}")
            continue
            
        # Extrai relações causais deste PDF
        relationships, entities = extractor.extract_from_text(text)
        
        print(f"  ✓ Encontradas {len(relationships)} relações e {len(entities)} entidades")
        
        # Agrega os resultados
        all_relationships.extend(relationships)
        all_entities.update(entities)
        
        # Libera memória
        del text, relationships, entities
    
    print(f"\n✓ Total agregado: {len(all_relationships)} relações, {len(all_entities)} entidades únicas")
    return all_relationships, list(all_entities)

def main():
    """
    Orquestra o pipeline completo de extração e análise de redes causais.
    """
    corpus_folder = "corpus"
    output_folder = "output"
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    print("=== PIPELINE DE ANÁLISE CAUSAL (Modo Incremental) ===\n")
    
    # Inicializa o extrator uma única vez
    print("=== 1. INICIALIZANDO EXTRATOR ===")
    extractor = CausalExtractor()
    
    # 2. Processa PDFs incrementalmente
    print("\n=== 2. PROCESSANDO PDFs INCREMENTALMENTE ===")
    relationships, entities = process_pdfs_incrementally(corpus_folder, extractor)
    
    if not relationships:
        print("Nenhuma relação causal foi extraída. Encerrando o processo.")
        return

    # 3. NOVA ETAPA: Filtragem de qualidade
    print("\n=== 3. APLICANDO FILTROS DE QUALIDADE ===")
    print(f"Antes da filtragem: {len(entities)} entidades, {len(relationships)} relações")
    
    # Filtra entidades
    filtered_entities = filter_entities(entities)
    
    # Filtra relacionamentos baseado nas entidades válidas
    filtered_relationships = filter_relationships(relationships, filtered_entities)
    
    print(f"Após filtragem: {len(filtered_entities)} entidades, {len(filtered_relationships)} relações")

    # 4. Gera relatórios
    print("\n=== 4. GERANDO RELATÓRIOS E ARQUIVOS CSV ===")
    relationships_df = save_relationships_to_csv(
        filtered_relationships, 
        extractor.nlp, 
        os.path.join(output_folder, "causal_relationships.csv")
    )
    generate_summary_report(
        relationships_df, 
        filtered_entities, 
        len(filtered_relationships), 
        os.path.join(output_folder, "relatorio_analise_causal.txt")
    )
    
    # 5. Constrói grafo e rede bayesiana
    print("\n=== 5. CONSTRUINDO GRAFO E REDE BAYESIANA ===")
    G = build_network_graph(filtered_relationships, filtered_entities)
    
    # DEBUG: Verificando estrutura do grafo antes de criar a rede bayesiana
    print("\n=== DEBUG: Verificando Estrutura ===")
    test_graph = nx.DiGraph(filtered_relationships[:100])  # Teste com subset
    try:
        cycles = list(nx.simple_cycles(test_graph))
        if cycles:
            print(f"⚠ Ciclos detectados: {len(cycles)} ciclos")
            print(f"  Exemplo de ciclo: {cycles[0]}")
    except:
        print("✓ Nenhum ciclo detectado no subset")
    
    bn_model, selected_entities = create_trained_bayesian_network(
        filtered_relationships, 
        top_n_entities=100
    )
    
    save_entities_to_csv(
        selected_entities, 
        os.path.join(output_folder, "top_entities.csv")
    )

    # 6. Visualização
    print("\n=== 6. GERANDO VISUALIZAÇÃO DA REDE ===")
    visualize_network(G, os.path.join(output_folder, "bayesian_network.html"))   
    
    # Resumo final
    print(f"\n{'='*60}")
    print(f"RESULTADOS FINAIS")
    print(f"{'='*60}")
    print(f"Entidades encontradas: {len(filtered_entities)}")
    print(f"Relacionamentos extraídos: {len(filtered_relationships)}")
    print(f"Entidades principais: {selected_entities[:10]}")
    print(f"\nArquivos gerados em '{output_folder}':")
    print(f"  • causal_relationships.csv")
    print(f"  • top_entities.csv")
    print(f"  • relatorio_analise_causal.txt")
    print(f"  • bayesian_network.html")
    print(f"  • bayesian_network_model.pkl")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
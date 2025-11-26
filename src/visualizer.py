import networkx as nx
from pyvis.network import Network
import os

def visualize_network(G, save_path="output/network_visualization.html"):
    """
    Gera a visualização usando o template robusto fornecido pelo usuário.
    """
    if not G or G.number_of_nodes() == 0:
        print("Grafo vazio, não é possível gerar visualização.")
        return

    print(f"INFO: Preparando visualização para {G.number_of_nodes()} nós...")

    # --- PASSO 1: Enriquecimento do Grafo (Preparar dados visuais) ---
    # Como vamos usar from_nx, precisamos injetar os atributos visuais direto no NetworkX
    
    # 1.1 Detecção de Comunidades (para colorir por grupos)
    try:
        # Tenta detectar comunidades para colorir clusters automaticamente
        communities = nx.community.greedy_modularity_communities(G.to_undirected())
        group_map = {}
        for i, community in enumerate(communities):
            for node in community:
                group_map[node] = i
    except:
        # Fallback se falhar
        group_map = {node: 0 for node in G.nodes()}

    # 1.2 Cálculo de Centralidade (para definir o tamanho dos nós)
    degrees = dict(G.degree())
    
    # Atualiza cada nó no NetworkX com atributos que o PyVis entende
    for node in G.nodes():
        # 'value' define o tamanho do nó na visualização (usado nas options de scaling)
        degree = degrees.get(node, 1)
        group_id = group_map.get(node, 0)
        
        # Injetamos os atributos diretamente no nó do NetworkX
        G.nodes[node]['value'] = degree
        G.nodes[node]['group'] = group_id
        G.nodes[node]['title'] = f"{node} (Conexões: {degree})" # Tooltip
        G.nodes[node]['label'] = node

    # --- PASSO 2: Configuração e Geração (Seu Código) ---
    
    # Cria a rede (notebook=True costuma ajudar na compatibilidade de templates locais)
    net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white", notebook=True, directed=True)
    
    # Importa o grafo já enriquecido
    net.from_nx(G)

    # Suas opções robustas (JSON)
    net.set_options("""
    var options = {
      "nodes": {
        "borderWidth": 2,
        "scaling": {
          "min": 15,
          "max": 50,
          "label": { "min": 14, "max": 30, "drawThreshold": 12, "maxVisible": 30 }
        },
        "font": {
          "size": 14,
          "face": "Tahoma"
        }
      },
      "edges": {
        "color": {
          "inherit": "from"
        },
        "smooth": {
          "type": "continuous"
        },
        "scaling":{
          "min": 1,
          "max": 15
        }
      },
      "physics": {
        "barnesHut": {
          "gravitationalConstant": -20000,
          "centralGravity": 0.1,
          "springLength": 250
        },
        "maxVelocity": 50,
        "minVelocity": 0.75,
        "stabilization": {
          "enabled": true,
          "iterations": 1000
        }
      }
    }
    """)

    # --- PASSO 3: Salvar ---
    try:
        # Garante que o diretório existe (caso o path venha com pastas)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        net.save_graph(save_path)
        print(f"INFO: Network visualization saved to '{save_path}'. Open this file in your browser.")
    except Exception as e:
        print(f"ERROR: Failed to save the graph: {e}")
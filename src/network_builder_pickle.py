import networkx as nx
from collections import defaultdict
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
import pickle # Para salvar o arquivo

def build_network_graph(relationships, entities):
    """Constrói um grafo NetworkX a partir das relações (Apenas visualização)."""
    G = nx.DiGraph()
    for entity in entities:
        G.add_node(entity)
    
    edge_weights = defaultdict(int)
    for cause, effect in relationships:
        if cause in entities and effect in entities:
            edge_weights[(cause, effect)] += 1
            
    for (cause, effect), weight in edge_weights.items():
        G.add_edge(cause, effect, weight=weight)
        
    return G

def create_trained_bayesian_network(relationships, output_file="output/bayesian_network_model.pkl", top_n_entities=20):
    """
    Cria a estrutura E preenche as tabelas de probabilidade (CPDs) 
    para tornar o modelo funcional e exportável.
    """
    # 1. Filtra as top entidades (igual ao seu código original)
    entity_freq = defaultdict(int)
    for cause, effect in relationships:
        entity_freq[cause] += 1
        entity_freq[effect] += 1
    
    top_entities_list = sorted(entity_freq.items(), key=lambda x: x[1], reverse=True)[:top_n_entities]
    selected_entities = set([entity for entity, freq in top_entities_list])
    
    filtered_relationships = [
        (cause, effect) for cause, effect in relationships
        if cause in selected_entities and effect in selected_entities and cause != effect
    ]
    
    try:
        model = DiscreteBayesianNetwork(filtered_relationships)
    except ValueError as e:
        print(f"Erro de ciclo detectado ou estrutura inválida: {e}")
        # Se houver ciclo, tentamos criar sem arestas e adicionar depois (avançado)
        # Mas para agora, vamos retornar erro limpo
        return None, []
    
    # Se houver nós isolados nos top entities que não entraram em relações, adicione-os
    # (Embora o filtro acima provavelmente evite isso, é bom garantir)
    existing_nodes = set(model.nodes())
    for entity in selected_entities:
        if entity not in existing_nodes:
            model.add_node(entity)

    print(f"Estrutura criada com {len(model.nodes())} nós. Gerando probabilidades sintéticas...")

    # 3. A Mágica: Criar CPDs Sintéticas
    # Como não temos dados de pacientes, assumimos lógica booleana (0=Ruim/Ausente, 1=Bom/Presente)
    # Lógica: Se os pais são "Bons", a chance do filho ser "Bom" aumenta.
    
    for node in model.nodes():
        parents = list(model.get_parents(node))
        
        if not parents:
            # Nó Raiz (sem pais): Assumimos 50% de chance para cada estado (0, 1)
            cpd = TabularCPD(variable=node, variable_card=2, values=[[0.5], [0.5]])
            
        else:
            # Nó Filho: Criamos uma tabela onde a presença dos pais aumenta a probabilidade do filho
            # Lógica simples: Se TODOS os pais forem 0, filho tem alta chance de ser 0.
            # Se pais forem 1, filho tem alta chance de ser 1.
            
            n_parents = len(parents)
            combinations = 2 ** n_parents # Total de combinações T/F dos pais
            
            # Vamos criar probabilidades simples. 
            # Ex: Se pai é presente, filho tem 80% de chance de ser presente.
            # Esta lógica pode ser refinada, mas serve para fazer a API rodar.
            probs_false = [] 
            probs_true = []
            
            # Itera sobre todas as combinações de estados dos pais
            # (pgmpy ordena binary: 00, 01, 10, 11...)
            for i in range(combinations):
                # Conta quantos pais são "True" (1) nessa combinação
                # (Truque binário para contar bits 1)
                active_parents = bin(i).count('1')
                ratio = active_parents / n_parents
                
                # Se mais pais são ativos, maior a chance do filho ser ativo (True)
                prob_true = 0.2 + (0.6 * ratio) # Varia de 20% a 80%
                prob_false = 1.0 - prob_true
                
                probs_false.append(prob_false)
                probs_true.append(prob_true)
            
            cpd = TabularCPD(
                variable=node, 
                variable_card=2, 
                values=[probs_false, probs_true],
                evidence=parents,
                evidence_card=[2] * n_parents
            )
            
        model.add_cpds(cpd)

    # 4. Validação e Salvamento
    try:
        if model.check_model():
            print(f"Modelo validado com sucesso! Salvando em {output_file}...")
            with open(output_file, 'wb') as f:
                pickle.dump(model, f)
            print("Arquivo salvo. Agora sua API pode carregar este arquivo!")
            return model, list(selected_entities)
    except Exception as e:
        print(f"Erro na validação do modelo: {e}")
        return None, []
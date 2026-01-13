import networkx as nx
from collections import defaultdict
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
import pickle

def build_network_graph(relationships, entities):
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

def remove_cycles_from_relationships(relationships):
    G = nx.DiGraph()
    G.add_edges_from(relationships)
    
    while True:
        try:
            cycle = nx.find_cycle(G, orientation='original')
            edge_to_remove = cycle[-1][:2]  # (source, target)
            G.remove_edge(*edge_to_remove)
            print(f"  ⚠ Removendo aresta {edge_to_remove} para quebrar ciclo")
        except nx.NetworkXNoCycle:
            break
    
    return list(G.edges())

def create_trained_bayesian_network(relationships, output_file="output/bayesian_network_model.pkl", top_n_entities=20):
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
    
    print("  Verificando e removendo ciclos...")
    acyclic_relationships = remove_cycles_from_relationships(filtered_relationships)
    print(f"  Relações após remoção de ciclos: {len(acyclic_relationships)}")
    
    try:
        model = DiscreteBayesianNetwork(acyclic_relationships)
    except ValueError as e:
        print(f"Erro crítico ao criar rede: {e}")
        return None, []
    
    selected_entities = list(model.nodes())

    print(f"Estrutura criada com {len(model.nodes())} nós. Gerando probabilidades sintéticas...")

    # Se os pais são "Bons", a chance do filho ser "Bom" aumenta.
    
    for node in model.nodes():
        parents = list(model.get_parents(node))
        
        if not parents:
            cpd = TabularCPD(variable=node, variable_card=2, values=[[0.5], [0.5]])
            
        else:            
            n_parents = len(parents)
            combinations = 2 ** n_parents
            
            probs_false = [] 
            probs_true = []
            
            for i in range(combinations):
                active_parents = bin(i).count('1')
                ratio = active_parents / n_parents
                
                prob_true = 0.2 + (0.6 * ratio)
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
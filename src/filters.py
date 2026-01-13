"""
Filtros para limpeza de entidades extraídas - VERSÃO MELHORADA.
"""
import re

# Lista expandida de termos genéricos
GENERIC_TERMS = {
    # Termos genéricos básicos
    'quality', 'intake', 'consumption', 'level', 'levels', 'status',
    'condition', 'conditions', 'factor', 'factors', 'effect', 'effects',
    'cause', 'causes', 'impact', 'impacts', 'influence', 'influences',
    'relationship', 'relationships', 'association', 'associations',
    
    # Verbos e ações genéricas
    'increase', 'increases', 'decrease', 'decreases', 'improve', 'improves',
    'reduction', 'reductions', 'release', 'releases', 'activity', 'activities',
    'treatment', 'treatments', 'intervention', 'interventions',
    'use', 'uses', 'exposure', 'exposures', 'response', 'responses',
    'production', 'productions', 'activation', 'activations',
    
    # Resultados/mudanças genéricas
    'improvement', 'improvements', 'change', 'changes', 'alteration', 'alterations',
    'shift', 'shifts', 'difference', 'differences', 'contrast', 'contrasts',
    'growth', 'decline', 'progression', 'regression',
    
    # Medidas/quantidades genéricas
    'duration', 'frequency', 'abundance', 'number', 'amount', 'degree',
    'concentration', 'prevalence', 'incidence', 'severity',
    'weight', 'mass', 'composition', 'diversity', 'range',
    
    # Capacidades/habilidades genéricas
    'ability', 'capacity', 'function', 'performance', 'work',
    'strength', 'resilience', 'sensitivity', 'resistance',
    
    # Conceitos abstratos
    'health', 'lack', 'presence', 'absence', 'combination', 'addition',
    
    # Termos de pesquisa/metodologia
    'study', 'studies', 'research', 'trial', 'trials', 'analysis',
    'data', 'results', 'findings', 'evidence', 'review',
    'author', 'authors', 'et al', 'table', 'figure',
    'randomized controlled trial', 'randomised controlled trials',
    'randomized clinical trial', 'rct', 'meta-analysis',
    'systematic review', 'cohort', 'placebo',
    
    # Termos médicos muito genéricos
    'patient', 'patients', 'individual', 'individuals', 'subject', 'subjects',
    'participant', 'participants', 'person', 'people', 'population',
    
    # Temporais genéricos
    'risk', 'development', 'occurrence', 'outcome', 'outcomes',
    'marker', 'markers', 'parameter', 'parameters',
}

# Whitelist - termos específicos que DEVEM ser mantidos
ALLOWED_SPECIFIC_TERMS = {
    # Condições médicas específicas
    'diabetes', 'obesity', 'hypertension', 'depression', 'anxiety',
    'nafld', 'non-alcoholic fatty liver disease', 'cardiovascular disease',
    'insulin resistance', 'metabolic syndrome', 'inflammation',
    'oxidative stress', 'cognitive function', 'cognitive decline',
    'constipation', 'diarrhea', 'insomnia', 'pain',
    
    # Intervenções específicas
    'exercise', 'aerobic exercise', 'endurance training', 'resistance training',
    'intermittent fasting', 'fasting', 'meditation', 'yoga',
    'physical exercise', 'strength training',
    
    # Nutrientes e compostos específicos
    'vitamin d', 'vitamin c', 'vitamin e', 'omega-3', 'omega-6',
    'fiber', 'protein', 'carbohydrate', 'glucose', 'insulin',
    'melatonin', 'serotonin', 'dopamine', 'cortisol',
    'curcumin', 'resveratrol', 'polyphenol', 'antioxidant',
    'pyrroloquinoline quinone', 'glynac', 'green tea extract',
    'psyllium', 'honey', 'probiotics', 'prebiotics',
    
    # Sono específico
    'sleep', 'sleep quality', 'sleep duration', 'rem sleep',
    'deep sleep', 'circadian rhythm',
    
    # Microbioma
    'gut microbiome', 'gut microbiota', 'microbiome', 'microbiota',
    'dysbiosis', 'bacterial diversity',
    
    # Biomarcadores específicos
    'hdl', 'ldl', 'triglycerides', 'cholesterol', 'glucose',
    'hba1c', 'crp', 'il-6', 'tnf-alpha',
    
    # Processos biológicos específicos
    'autophagy', 'apoptosis', 'glycolysis', 'mitochondrial function',
    'insulin sensitivity', 'glucose tolerance',
}

# Padrões para detectar lixo
INVALID_PATTERNS = [
    r'^\d+\s+(mg|ml|ng|minute|hour|day|week)',  # Dosagens/tempo
    r'^\d+[\d\s\-\.]*$',  # Apenas números
    r'^[a-z]{1,2}$',  # Letras isoladas (a, b, et)
    r'\d{4}',  # Anos
    r'p\s*[<>=]\s*0\.\d+',  # P-valores
    r'et\s+al',  # Et al
    r'fig(ure)?\s*\d+',  # Figuras
    r'table\s*\d+',  # Tabelas
]

def is_invalid_pattern(entity):
    """Detecta padrões inválidos usando regex."""
    entity_lower = entity.lower().strip()
    for pattern in INVALID_PATTERNS:
        if re.search(pattern, entity_lower):
            return True
    return False

def is_generic_term(entity):
    """Verifica se a entidade é um termo genérico."""
    entity_lower = entity.lower().strip()
    
    # Prioridade 1: Whitelist (se estiver aqui, SEMPRE mantém)
    if entity_lower in ALLOWED_SPECIFIC_TERMS:
        return False
    
    # Prioridade 2: Termos genéricos
    if entity_lower in GENERIC_TERMS:
        return True
    
    # Prioridade 3: Padrões inválidos
    if is_invalid_pattern(entity_lower):
        return True
    
    return False

def is_too_short(entity, min_length=4):
    """Remove entidades muito curtas (aumentado de 3 para 4)."""
    return len(entity.strip()) < min_length

def is_too_long(entity, max_length=60):
    """Remove entidades muito longas."""
    return len(entity.strip()) > max_length

def has_too_many_words(entity, max_words=5):
    """Remove entidades com muitas palavras (aumentado de 4 para 5)."""
    words = entity.split()
    
    # Permite frases compostas importantes
    if len(words) <= max_words:
        return False
    
    # Exceção: nomes de compostos químicos podem ser longos
    if any(term in entity.lower() for term in ['acid', 'oxide', 'quinone', 'supplementation']):
        return len(words) > 7
    
    return True

def is_numeric_only(entity):
    """Remove entidades que são apenas números."""
    cleaned = entity.strip().replace('.', '').replace(',', '').replace('-', '')
    return cleaned.isdigit()

def clean_entity(entity):
    """Limpa e normaliza uma entidade individual."""
    if not entity:
        return ""
    
    # Remove espaços extras
    entity = ' '.join(entity.split())
    
    # Remove pontuação no final
    entity = entity.rstrip('.,;:!?')
    
    # Converte para minúsculas
    entity = entity.lower()
    
    # Remove artigos e preposições no início
    prefixes_to_remove = ['the ', 'a ', 'an ', 'of ', 'in ', 'on ', 'at ', 'for ', 'with ']
    for prefix in prefixes_to_remove:
        if entity.startswith(prefix):
            entity = entity[len(prefix):]
    
    # Remove sufixos desnecessários
    suffixes_to_remove = [' level', ' levels', ' status', ' condition']
    for suffix in suffixes_to_remove:
        if entity.endswith(suffix):
            entity = entity[:-len(suffix)]
    
    return entity.strip()

def filter_entities(entities, verbose=True):
    """
    Filtra lista de entidades removendo termos genéricos e inválidos.
    """
    filtered = set()
    removed_by_reason = {
        'too_short': 0,
        'too_long': 0,
        'too_many_words': 0,
        'numeric': 0,
        'generic': 0,
        'invalid_pattern': 0
    }
    
    for entity in entities:
        if not entity or not isinstance(entity, str):
            continue
        
        # Limpa a entidade
        cleaned = clean_entity(entity)
        
        if not cleaned:
            continue
        
        # Aplica filtros em ordem
        if is_too_short(cleaned):
            removed_by_reason['too_short'] += 1
            continue
            
        if is_too_long(cleaned):
            removed_by_reason['too_long'] += 1
            continue
            
        if has_too_many_words(cleaned):
            removed_by_reason['too_many_words'] += 1
            continue
            
        if is_numeric_only(cleaned):
            removed_by_reason['numeric'] += 1
            continue
        
        if is_invalid_pattern(cleaned):
            removed_by_reason['invalid_pattern'] += 1
            continue
            
        if is_generic_term(cleaned):
            removed_by_reason['generic'] += 1
            continue
        
        filtered.add(cleaned)
    
    if verbose:
        total_removed = sum(removed_by_reason.values())
        print(f"  Filtro de Entidades:")
        print(f"    • Original: {len(entities)} entidades")
        print(f"    • Filtradas: {len(filtered)} entidades")
        print(f"    • Removidas: {total_removed} ({(total_removed/len(entities)*100):.1f}%)")
        print(f"    • Motivos:")
        for reason, count in removed_by_reason.items():
            if count > 0:
                print(f"      - {reason}: {count}")
    
    return filtered

def filter_relationships(relationships, valid_entities, verbose=True):
    """
    Filtra relacionamentos para manter apenas aqueles com entidades válidas.
    """
    filtered = []
    removed_reasons = {
        'invalid_entity': 0,
        'self_loop': 0,
        'duplicate': 0
    }
    
    seen = set()
    
    for cause, effect in relationships:
        cause_clean = clean_entity(cause)
        effect_clean = clean_entity(effect)
        
        # Remove auto-relações
        if cause_clean == effect_clean:
            removed_reasons['self_loop'] += 1
            continue
        
        # Verifica se ambas as entidades são válidas
        if cause_clean not in valid_entities or effect_clean not in valid_entities:
            removed_reasons['invalid_entity'] += 1
            continue
        
        # Remove duplicatas
        rel_tuple = (cause_clean, effect_clean)
        if rel_tuple in seen:
            removed_reasons['duplicate'] += 1
            continue
        
        seen.add(rel_tuple)
        filtered.append(rel_tuple)
    
    if verbose:
        total_removed = sum(removed_reasons.values())
        print(f"  Filtro de Relacionamentos:")
        print(f"    • Original: {len(relationships)} relações")
        print(f"    • Filtradas: {len(filtered)} relações")
        print(f"    • Removidas: {total_removed} ({(total_removed/len(relationships)*100):.1f}%)")
        print(f"    • Motivos:")
        for reason, count in removed_reasons.items():
            if count > 0:
                print(f"      - {reason}: {count}")
    
    return filtered
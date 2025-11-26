import spacy
import re
from spacy.lang.en.stop_words import STOP_WORDS

class CausalExtractor:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_lg")
        self.nlp.max_length = 3000000
        
        self.causal_patterns = [
            'cause', 'lead', 'result', 'produce', 'contribute', 'associate', 
            'link', 'affect', 'influence', 'induce', 'trigger', 'promote', 
            'inhibit', 'prevent', 'increase', 'decrease', 'reduce', 'improve'
        ]
        
        # 1. Lista de "poluição" (palavras que indicam quantidade ou estado, não a entidade em si)
        self.prefixes_to_remove = [
            r'\b(increased|decreased|reduced|improved|enhanced|high|low|elevated|poor|good|bad|chronic|acute|levels? of|rates? of|risk of)\b',
            r'\b(significantly|associated|linked|related)\b'
        ]
        
        # 2. Dicionário de Sinônimos (Mapeamento manual para forçar agrupamento)
        # Aqui você define suas "regras de ouro" para o domínio de Biohacking
        self.concept_map = {
            'sleep quality': 'sleep',
            'quality of sleep': 'sleep',
            'restful sleep': 'sleep',
            'sleeping': 'sleep',
            'insomnia': 'sleep', # Debate: Insônia é distúrbio, mas visualmente pode querer agrupar.
            'weight loss': 'weight',
            'body weight': 'weight',
            'obesity': 'weight',
            'physical activity': 'exercise',
            'mental health': 'mental state',
            'anxiety': 'stress/anxiety',
            'psychological stress': 'stress/anxiety'
        }
        
    def _normalize_entity(self, text):
        """
        Limpa e padroniza o nome da entidade.
        Ex: "increased sleep quality" -> "sleep"
        """
        if not text: return None
        
        clean_text = text.lower().strip()
        
        # Passo A: Remove prefixos de quantidade/estado (ex: "increased")
        for pattern in self.prefixes_to_remove:
            clean_text = re.sub(pattern, '', clean_text).strip()
            
        # Passo B: Remove espaços extras gerados pela remoção
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        
        # Passo C: Checa o dicionário de conceitos (Mapeamento direto)
        # Se a palavra limpa estiver no mapa, retorna o valor canônico
        if clean_text in self.concept_map:
            return self.concept_map[clean_text]
            
        # Passo D: Lematização básica (plural -> singular)
        # Ex: "bananas" -> "banana"
        # Usamos o próprio spacy para isso, mas para performance aqui faremos simples se necessário
        # Nota: O processamento pesado já foi feito antes, aqui é string pura.
        
        return clean_text

    def _clean_entity_text(self, text):
        # ... (Mantendo a lógica original de limpeza básica de caracteres) ...
        cleaned = re.sub(r'\[[\d\s,;-]+\]|\(\s*\d+\s*\)', '', text)
        cleaned = re.sub(r'[^\w\s-]', ' ', cleaned)
        cleaned = re.sub(r'\s-\s|\s-\b|\b-\s', ' ', cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip().lower()
        
        if not cleaned or len(cleaned) <= 3: return None
        
        stop_words_boundary = set(STOP_WORDS)
        # Adicionei mais stop words comuns em artigos
        stop_words_boundary.update(['the', 'a', 'an', 'of', 'in', 'for', 'on', 'with', 'as', 'by', 'at', 'to', 'between', 'among'])
        
        words = cleaned.split()
        while words and words[0] in stop_words_boundary: words.pop(0)
        while words and words[-1] in stop_words_boundary: words.pop()
        
        if not words: return None
        cleaned = ' '.join(words)
        
        generic_terms = {'study', 'result', 'results', 'research', 'analysis', 'data', 'finding', 'findings', 
                        'increase', 'decrease', 'effect', 'change', 'changes', 'group', 'level', 'levels', 
                        'rate', 'rates', 'author', 'method', 'conclusion', 'introduction', 'expression', 
                        'risk', 'example', 'comparison', 'association', 'evidence'}
        
        if cleaned in generic_terms: return None
        
        # --- AQUI ENTRA A NOVA NORMALIZAÇÃO ---
        final_entity = self._normalize_entity(cleaned)
        
        # Verificação final pós-normalização (pode ter ficado vazio ou virado termo genérico)
        if not final_entity or len(final_entity) < 3: return None
        if final_entity in generic_terms: return None
        
        return final_entity

    def _is_meaningful_relationship(self, cause, effect):
        if not cause or not effect or cause == effect: return False
        
        # Lógica de overlap para evitar (sleep -> sleep quality) que agora viraria (sleep -> sleep)
        if cause == effect: return False
        
        cause_words = set(cause.split())
        effect_words = set(effect.split())
        if not cause_words or not effect_words: return False
        
        overlap = len(cause_words & effect_words) / min(len(cause_words), len(effect_words))
        return overlap < 0.8

    def extract_causal_relationships(self, doc):
        relationships = []
        for sent in doc.sents:
            for token in sent:
                if token.lemma_ in self.causal_patterns:
                    causes, effects = [], []
                    
                    # Extração de Sujeitos (Causas)
                    for child in token.children:
                        if child.dep_ in ('nsubj', 'nsubjpass'):
                            causes.extend([child] + list(child.conjuncts))
                    
                    # Extração de Objetos (Efeitos)
                    for child in token.children:
                        if child.dep_ in ('dobj', 'attr'):
                            effects.extend([child] + list(child.conjuncts))
                            
                    # Fallback para preposições (ex: "leads TO x")
                    if not effects:
                        for prep in (c for c in token.children if c.dep_ == 'prep'):
                            for pobj in (p for p in prep.children if p.dep_ == 'pobj'):
                                effects.extend([pobj] + list(pobj.conjuncts))
                    
                    if causes and effects:
                        for cause_token in causes:
                            for effect_token in effects:
                                # Captura o Noun Chunk completo para contexto
                                cause_text = next((c.text for c in sent.noun_chunks if c.start <= cause_token.i < c.end), cause_token.text)
                                effect_text = next((c.text for c in sent.noun_chunks if c.start <= effect_token.i < c.end), effect_token.text)
                                
                                cause_clean = self._clean_entity_text(cause_text)
                                effect_clean = self._clean_entity_text(effect_text)
                                
                                if self._is_meaningful_relationship(cause_clean, effect_clean):
                                    relationships.append((cause_clean, effect_clean))
        return relationships

    def extract_from_text(self, text):
        self.nlp.max_length = len(text) + 100000
        doc = self.nlp(text)
        relationships = self.extract_causal_relationships(doc)
        
        entities = set()
        for cause, effect in relationships:
            entities.add(cause)
            entities.add(effect)
            
        return relationships, entities
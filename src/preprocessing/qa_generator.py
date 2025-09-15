"""Question and answer dataset generator.

This module defines a `QADatasetGenerator` class used to create a
supervised instruction dataset from preprocessed document chunks. The
generator extracts named entities using spaCy and crafts synthetic
questions based on templates. Answers are generated heuristically
from the context, though production implementations may utilise a
language model to generate high‑quality answers. Generated Q&A pairs
are intended for training or fine‑tuning a language model.
"""

from __future__ import annotations

from typing import List, Dict
import json
import random

import spacy


class QADatasetGenerator:
    """Generates question/answer pairs from text chunks.

    The generator uses a spaCy model to extract entities from each
    chunk and constructs questions around those entities using
    pre‑defined templates. Answers are extracted from the context
    heuristically. This simplified approach provides a starting point
    for building a more sophisticated Q&A dataset.
    """

    def __init__(self,
                 spacy_model: str = 'pt_core_news_lg') -> None:
        """Initializes the generator.

        Parameters
        ----------
        spacy_model: str
            Name of the spaCy model to use for entity recognition.
        """
        self.nlp = spacy.load(spacy_model)
        # Question templates keyed by category
        self.question_templates = {
            'compliance': [
                "Quais são os requisitos de {topic} segundo as normas?",
                "Como implementar {topic} em conformidade com a legislação?",
                "Quais são as penalidades por não cumprimento de {topic}?",
            ],
            'financial': [
                "Qual o impacto de {topic} nos resultados financeiros?",
                "Como {topic} afeta a demonstração de resultados?",
                "Quais são os indicadores financeiros relacionados a {topic}?",
            ],
            'operational': [
                "Como implementar {topic} na operação da empresa?",
                "Quais são as melhores práticas para {topic}?",
                "Que recursos são necessários para {topic}?",
            ],
        }

    def extract_entities(self, text: str) -> List[str]:
        """Extracts named entities relevant for question generation.

        Named entities such as organisations, people and miscellaneous
        categories are extracted from the context. Only entities with
        a minimum length are retained to avoid trivial topics.

        Parameters
        ----------
        text: str
            Input text from which to extract entities.

        Returns
        -------
        List[str]
            A list of unique entity strings.
        """
        doc = self.nlp(text)
        entities = set()
        for ent in doc.ents:
            if ent.label_ in {'ORG', 'MISC', 'PER'} and len(ent.text) > 3:
                entities.add(ent.text)
        return list(entities)

    def generate_answer(self, question: str, context: str) -> str:
        """Generates a simple answer from the context.

        This heuristic approach looks for sentences containing terms
        from the question. If found, it returns the first few relevant
        sentences. Otherwise, it returns the first sentence of the
        context. For production use, integrating a language model or
        curated data would yield higher quality answers.

        Parameters
        ----------
        question: str
            The generated question.
        context: str
            The document chunk used as the source for the answer.

        Returns
        -------
        str
            A generated answer derived from the context.
        """
        sentences = context.split('.')
        terms = [word.lower() for word in question.split()]
        relevant_sentences = [s.strip() for s in sentences if any(term in s.lower() for term in terms)]
        if relevant_sentences:
            return '. '.join(relevant_sentences[:3]).strip() + '.'
        return sentences[0].strip() + '.' if sentences else "Informação não disponível."

    def generate_qa_pairs(self,
                          chunks: List[str],
                          target_count: int = 15000) -> List[Dict[str, str]]:
        """Generates question/answer pairs from text chunks.

        For each document chunk, the generator extracts entities and
        constructs 2–3 questions using random templates. Answers are
        derived heuristically from the context. The generation stops
        once the desired number of Q&A pairs is reached or all
        chunks are processed.

        Parameters
        ----------
        chunks: List[str]
            A list of context chunks from which to generate Q&A pairs.
        target_count: int
            Maximum number of Q&A pairs to generate.

        Returns
        -------
        List[Dict[str, str]]
            A list of dictionaries containing question, context,
            answer, category and source metadata.
        """
        qa_pairs: List[Dict[str, str]] = []
        for chunk in chunks:
            entities = self.extract_entities(chunk)
            # For each chunk generate 2–3 questions
            num_questions = random.randint(2, 3)
            for _ in range(num_questions):
                category = random.choice(list(self.question_templates.keys()))
                template = random.choice(self.question_templates[category])
                if entities:
                    topic = random.choice(entities)
                    question = template.format(topic=topic)
                    answer = self.generate_answer(question, chunk)
                    qa_pairs.append({
                        'question': question,
                        'context': chunk,
                        'answer': answer,
                        'category': category,
                        'source': 'generated'
                    })
                if len(qa_pairs) >= target_count:
                    break
            if len(qa_pairs) >= target_count:
                break
        return qa_pairs

    def save_to_json(self,
                     qa_pairs: List[Dict[str, str]],
                     output_path: str) -> None:
        """Saves generated Q&A pairs to a JSON file.

        Parameters
        ----------
        qa_pairs: List[Dict[str, str]]
            The list of generated question/answer pairs.
        output_path: str
            Path to the JSON file where the data will be saved.
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Example demonstration: generate Q&A pairs from a couple of chunks
    example_chunks = [
        "A ANPD publicou diretrizes para sistemas de IA exigindo transparência algorítmica e minimização de dados pessoais.",
        "O Banco Central anunciou novas normas para fintechs que impactarão diretamente as PMEs no setor financeiro."
    ]
    generator = QADatasetGenerator()
    pairs = generator.generate_qa_pairs(example_chunks, target_count=10)
    print(json.dumps(pairs, ensure_ascii=False, indent=2))
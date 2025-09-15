"""Semantic document chunking utilities.

This module defines a `SemanticChunker` class that uses spaCy and
sentence-transformers to split long documents into semantically
coherent chunks. The purpose is to create segments of text of
manageable size while preserving contextual integrity, which is
essential for effective retrieval in Retrieval-Augmented Generation
systems.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from sentence_transformers import SentenceTransformer


class SemanticChunker:
    """Segments documents into semantically coherent chunks.

    The chunker leverages spaCy for sentence segmentation and a
    multilingual sentence transformer model to compute sentence
    embeddings. It groups sentences together based on cosine
    similarity until a maximum chunk size or similarity threshold is
    reached.
    """

    def __init__(self,
                 model_name: str = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
                 spacy_model: str = 'pt_core_news_lg') -> None:
        """Initializes the chunker.

        Parameters
        ----------
        model_name: str
            Name of the sentence transformer model used to generate
            embeddings. Defaults to a multilingual model appropriate
            for Portuguese.
        spacy_model: str
            Name of the spaCy model used for sentence segmentation.
        """
        # Load spaCy model for Portuguese
        self.nlp = spacy.load(spacy_model)
        # Load sentence transformer for multilingual embeddings
        self.embedder = SentenceTransformer(model_name)

    def chunk_document(self,
                       text: str,
                       max_chunk_size: int = 500,
                       similarity_threshold: float = 0.75) -> List[str]:
        """Splits text into semantically coherent chunks.

        Given a document string, this function divides the text into
        sentences, computes embeddings for each sentence, and groups
        sentences together into chunks. A new chunk is started when
        the similarity between the current sentence and the average
        embedding of the current chunk falls below a threshold or when
        the chunk length exceeds `max_chunk_size` tokens. Token counts
        are approximated by word counts.

        Parameters
        ----------
        text: str
            The text to be chunked.
        max_chunk_size: int
            Maximum number of tokens (approximated by words) per chunk.
        similarity_threshold: float
            Cosine similarity threshold for adding a sentence to the
            current chunk.

        Returns
        -------
        List[str]
            A list of chunk strings preserving semantic coherence.
        """
        # Use spaCy to segment into sentences
        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]
        if not sentences:
            return []

        # Compute embeddings for each sentence; this can be memory intensive for long docs
        embeddings = self.embedder.encode(sentences)

        chunks: List[str] = []
        current_chunk: List[str] = [sentences[0]]
        current_embeddings = [embeddings[0]]

        for sentence, embedding in zip(sentences[1:], embeddings[1:]):
            # Compute mean embedding of current chunk
            mean_embedding = np.mean(current_embeddings, axis=0).reshape(1, -1)
            sentence_embedding = embedding.reshape(1, -1)
            similarity = cosine_similarity(mean_embedding, sentence_embedding)[0][0]
            # Approximate token count as number of words
            potential_chunk = " ".join(current_chunk + [sentence])
            token_count = len(potential_chunk.split())

            if similarity >= similarity_threshold and token_count <= max_chunk_size:
                # Append sentence to current chunk
                current_chunk.append(sentence)
                current_embeddings.append(embedding)
            else:
                # Finish current chunk and start a new one
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_embeddings = [embedding]

        # Add final chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks


if __name__ == "__main__":
    # Quick demo: break a sample text into chunks
    sample_text = (
        "A Lei Geral de Proteção de Dados (LGPD) estabelece regras sobre coleta, armazenamento, "
        "tratamento e compartilhamento de dados pessoais, impondo mais proteção e penalidades "
        "para o não cumprimento. Esta lei é considerada um marco legal para a proteção de "
        "dados pessoais no Brasil e altera o marco civil da Internet. Ela se aplica a quaisquer "
        "operações de tratamento de dados pessoais, como as que se encontram em plataformas de "
        "e-commerce, redes sociais, empresas e entidades públicas e privadas."
    )
    chunker = SemanticChunker()
    docs = chunker.chunk_document(sample_text, max_chunk_size=50)
    print("\n--- CHUNKS ---\n")
    for idx, chunk in enumerate(docs, start=1):
        print(f"Chunk {idx}: {chunk}\n")
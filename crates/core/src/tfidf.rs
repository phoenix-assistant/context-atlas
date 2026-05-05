use std::collections::HashMap;

use crate::chunks::Chunk;

/// TF-IDF scorer for computing chunk importance
pub struct TfIdfScorer;

impl TfIdfScorer {
    /// Score all chunks by TF-IDF importance.
    /// Returns chunks with importance field populated (0.0-1.0 normalized).
    pub fn score(chunks: &mut [Chunk]) {
        if chunks.is_empty() {
            return;
        }

        let n_docs = chunks.len() as f64;

        // Build document frequency map
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut chunk_terms: Vec<HashMap<String, usize>> = Vec::with_capacity(chunks.len());

        for chunk in chunks.iter() {
            let terms = tokenize(&chunk.text);
            let mut tf_map: HashMap<String, usize> = HashMap::new();
            let mut seen: HashMap<String, bool> = HashMap::new();

            for term in &terms {
                *tf_map.entry(term.clone()).or_insert(0) += 1;
                if !seen.contains_key(term) {
                    *df.entry(term.clone()).or_insert(0) += 1;
                    seen.insert(term.clone(), true);
                }
            }
            chunk_terms.push(tf_map);
        }

        // Compute TF-IDF scores per chunk
        let mut scores: Vec<f64> = Vec::with_capacity(chunks.len());

        for tf_map in &chunk_terms {
            let total_terms: usize = tf_map.values().sum();
            if total_terms == 0 {
                scores.push(0.0);
                continue;
            }

            let mut chunk_score: f64 = 0.0;
            for (term, &count) in tf_map {
                let tf = count as f64 / total_terms as f64;
                let idf = if let Some(&doc_freq) = df.get(term) {
                    (n_docs / doc_freq as f64).ln() + 1.0
                } else {
                    1.0
                };
                chunk_score += tf * idf;
            }
            scores.push(chunk_score);
        }

        // Normalize to 0.0-1.0
        let max_score = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min_score = scores.iter().cloned().fold(f64::INFINITY, f64::min);
        let range = max_score - min_score;

        for (i, chunk) in chunks.iter_mut().enumerate() {
            chunk.importance = if range > 0.0 {
                (scores[i] - min_score) / range
            } else {
                0.5 // All equal importance
            };
        }
    }
}

/// Simple tokenization: lowercase, split on non-alphanumeric, filter short/stop words
fn tokenize(text: &str) -> Vec<String> {
    let stop_words: &[&str] = &[
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above", "below",
        "between", "out", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "each",
        "every", "both", "few", "more", "most", "other", "some", "such", "no",
        "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "just", "because", "but", "and", "or", "if", "while", "that", "this",
        "it", "its", "he", "she", "they", "them", "their", "we", "you", "i",
    ];

    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 2 && !stop_words.contains(w))
        .map(String::from)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::{ChunkStrategy, Chunker};

    #[test]
    fn test_tfidf_scoring() {
        let text = "Critical algorithm implementation details for the neural network architecture with backpropagation and gradient optimization.\n\nGeneric filler padding nothing here.\n\nNovel approach to transformer attention mechanisms with sparse computation and efficient memory usage patterns.";
        let chunker = Chunker::new(ChunkStrategy::Paragraph);
        let mut chunks = chunker.chunk(text);
        TfIdfScorer::score(&mut chunks);

        // All should have importance between 0 and 1
        for chunk in &chunks {
            assert!(chunk.importance >= 0.0 && chunk.importance <= 1.0);
        }

        // At least one chunk should have high importance and one lower
        let max_imp = chunks.iter().map(|c| c.importance).fold(0.0_f64, f64::max);
        let min_imp = chunks.iter().map(|c| c.importance).fold(1.0_f64, f64::min);
        // TF-IDF should differentiate between chunks
        assert!(max_imp > min_imp || chunks.len() < 2);
    }
}

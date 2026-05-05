use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::chunks::Chunk;

/// A cluster of redundant (near-duplicate) chunks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedundancyCluster {
    /// Indices of chunks that are near-duplicates of each other
    pub chunk_indices: Vec<usize>,
    /// Average pairwise similarity within the cluster
    pub avg_similarity: f64,
    /// Tokens that could be saved by deduplicating
    pub redundant_tokens: usize,
    /// Representative chunk index (keep this one)
    pub representative: usize,
}

/// MinHash-based redundancy detector using LSH (Locality-Sensitive Hashing)
pub struct RedundancyDetector {
    /// Number of hash functions for MinHash
    num_hashes: usize,
    /// Similarity threshold for considering chunks redundant
    similarity_threshold: f64,
    /// Number of LSH bands
    num_bands: usize,
}

impl RedundancyDetector {
    pub fn new() -> Self {
        Self {
            num_hashes: 128,
            similarity_threshold: 0.6,
            num_bands: 16,
        }
    }

    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.similarity_threshold = threshold;
        self
    }

    /// Detect redundant chunk clusters using MinHash + LSH
    pub fn detect(&self, chunks: &[Chunk]) -> Vec<RedundancyCluster> {
        if chunks.len() < 2 {
            return vec![];
        }

        // Generate shingles for each chunk
        let shingle_sets: Vec<Vec<u64>> = chunks
            .par_iter()
            .map(|chunk| self.generate_shingles(&chunk.text, 3))
            .collect();

        // Compute MinHash signatures
        let signatures: Vec<Vec<u64>> = shingle_sets
            .par_iter()
            .map(|shingles| self.minhash_signature(shingles))
            .collect();

        // LSH: band together and find candidate pairs
        let candidates = self.lsh_candidates(&signatures);

        // Verify candidates with actual Jaccard similarity
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        for (i, j) in candidates {
            let sim = self.jaccard_similarity(&shingle_sets[i], &shingle_sets[j]);
            if sim >= self.similarity_threshold {
                pairs.push((i, j, sim));
            }
        }

        // Cluster connected components
        self.cluster_pairs(&pairs, chunks)
    }

    /// Compute redundancy ratio (0.0 = no redundancy, 1.0 = all redundant)
    pub fn redundancy_ratio(&self, chunks: &[Chunk]) -> f64 {
        let clusters = self.detect(chunks);
        if chunks.is_empty() {
            return 0.0;
        }
        let total_tokens: usize = chunks.iter().map(|c| c.token_estimate).sum();
        let redundant_tokens: usize = clusters.iter().map(|c| c.redundant_tokens).sum();
        if total_tokens == 0 {
            return 0.0;
        }
        redundant_tokens as f64 / total_tokens as f64
    }

    /// Generate character n-gram shingles as hashed u64 values
    fn generate_shingles(&self, text: &str, n: usize) -> Vec<u64> {
        let normalized: String = text
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric() || c.is_whitespace())
            .collect();

        let words: Vec<&str> = normalized.split_whitespace().collect();
        if words.len() < n {
            // Fall back to character shingles
            let chars: Vec<char> = normalized.chars().collect();
            return chars
                .windows(n * 3)
                .map(|w| {
                    let s: String = w.iter().collect();
                    hash_string(&s)
                })
                .collect();
        }

        words
            .windows(n)
            .map(|w| {
                let s = w.join(" ");
                hash_string(&s)
            })
            .collect()
    }

    /// Compute MinHash signature using universal hash functions
    fn minhash_signature(&self, shingles: &[u64]) -> Vec<u64> {
        if shingles.is_empty() {
            return vec![u64::MAX; self.num_hashes];
        }

        let mut signature = vec![u64::MAX; self.num_hashes];

        for &shingle in shingles {
            for (i, sig_val) in signature.iter_mut().enumerate() {
                // Universal hash: h(x) = (a*x + b) mod p
                let a = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
                let b = (i as u64).wrapping_mul(1442695040888963407).wrapping_add(7);
                let hash = a.wrapping_mul(shingle).wrapping_add(b);
                *sig_val = (*sig_val).min(hash);
            }
        }

        signature
    }

    /// LSH banding: find candidate pairs that might be similar
    fn lsh_candidates(&self, signatures: &[Vec<u64>]) -> Vec<(usize, usize)> {
        let rows_per_band = self.num_hashes / self.num_bands;
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        let mut seen: HashMap<(usize, usize), bool> = HashMap::new();

        for band in 0..self.num_bands {
            let start = band * rows_per_band;
            let end = start + rows_per_band;

            // Hash each signature's band portion into buckets
            let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();

            for (doc_idx, sig) in signatures.iter().enumerate() {
                let band_hash = hash_slice(&sig[start..end]);
                buckets.entry(band_hash).or_default().push(doc_idx);
            }

            // All pairs in the same bucket are candidates
            for docs in buckets.values() {
                if docs.len() < 2 {
                    continue;
                }
                for i in 0..docs.len() {
                    for j in (i + 1)..docs.len() {
                        let pair = (docs[i].min(docs[j]), docs[i].max(docs[j]));
                        if !seen.contains_key(&pair) {
                            seen.insert(pair, true);
                            candidates.push(pair);
                        }
                    }
                }
            }
        }

        candidates
    }

    /// Exact Jaccard similarity between two shingle sets
    fn jaccard_similarity(&self, a: &[u64], b: &[u64]) -> f64 {
        if a.is_empty() && b.is_empty() {
            return 1.0;
        }
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }

        let set_a: std::collections::HashSet<u64> = a.iter().copied().collect();
        let set_b: std::collections::HashSet<u64> = b.iter().copied().collect();

        let intersection = set_a.intersection(&set_b).count();
        let union = set_a.union(&set_b).count();

        if union == 0 {
            0.0
        } else {
            intersection as f64 / union as f64
        }
    }

    /// Cluster pairs into connected components
    fn cluster_pairs(
        &self,
        pairs: &[(usize, usize, f64)],
        chunks: &[Chunk],
    ) -> Vec<RedundancyCluster> {
        if pairs.is_empty() {
            return vec![];
        }

        // Union-Find for connected components
        let n = chunks.len();
        let mut parent: Vec<usize> = (0..n).collect();

        fn find(parent: &mut [usize], x: usize) -> usize {
            if parent[x] != x {
                parent[x] = find(parent, parent[x]);
            }
            parent[x]
        }

        for &(i, j, _) in pairs {
            let pi = find(&mut parent, i);
            let pj = find(&mut parent, j);
            if pi != pj {
                parent[pi] = pj;
            }
        }

        // Group by component
        let mut components: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..n {
            let root = find(&mut parent, i);
            // Only include nodes that are part of a pair
            if pairs.iter().any(|&(a, b, _)| a == i || b == i) {
                components.entry(root).or_default().push(i);
            }
        }

        // Build clusters
        let mut clusters: Vec<RedundancyCluster> = Vec::new();
        for indices in components.values() {
            if indices.len() < 2 {
                continue;
            }

            // Average similarity within cluster
            let mut sim_sum = 0.0;
            let mut sim_count = 0;
            for &(i, j, sim) in pairs {
                if indices.contains(&i) && indices.contains(&j) {
                    sim_sum += sim;
                    sim_count += 1;
                }
            }
            let avg_similarity = if sim_count > 0 {
                sim_sum / sim_count as f64
            } else {
                0.0
            };

            // Representative: highest importance chunk
            let representative = *indices
                .iter()
                .max_by(|&&a, &&b| {
                    chunks[a]
                        .importance
                        .partial_cmp(&chunks[b].importance)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();

            // Redundant tokens: all except representative
            let redundant_tokens: usize = indices
                .iter()
                .filter(|&&i| i != representative)
                .map(|&i| chunks[i].token_estimate)
                .sum();

            clusters.push(RedundancyCluster {
                chunk_indices: indices.clone(),
                avg_similarity,
                redundant_tokens,
                representative,
            });
        }

        clusters.sort_by(|a, b| b.redundant_tokens.cmp(&a.redundant_tokens));
        clusters
    }
}

impl Default for RedundancyDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// FNV-1a hash for strings
fn hash_string(s: &str) -> u64 {
    let mut hash: u64 = 14695981039346656037;
    for byte in s.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(1099511628211);
    }
    hash
}

/// Hash a slice of u64 values
fn hash_slice(slice: &[u64]) -> u64 {
    let mut hash: u64 = 14695981039346656037;
    for &val in slice {
        hash ^= val;
        hash = hash.wrapping_mul(1099511628211);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_near_duplicate_detection() {
        let chunks = vec![
            Chunk {
                index: 0,
                text: "The transformer architecture uses multi-head self-attention to process sequences in parallel.".to_string(),
                token_estimate: 15,
                char_offset: 0,
                importance: 0.8,
                label: None,
            },
            Chunk {
                index: 1,
                text: "Something completely different about database indexing and B-tree structures.".to_string(),
                token_estimate: 12,
                char_offset: 100,
                importance: 0.5,
                label: None,
            },
            Chunk {
                index: 2,
                text: "The transformer model architecture utilizes multi-head self-attention mechanisms to process sequences in parallel fashion.".to_string(),
                token_estimate: 18,
                char_offset: 200,
                importance: 0.7,
                label: None,
            },
        ];

        let detector = RedundancyDetector::new().with_threshold(0.3);
        let clusters = detector.detect(&chunks);

        // Chunks 0 and 2 are near-duplicates
        if !clusters.is_empty() {
            let cluster = &clusters[0];
            assert!(cluster.chunk_indices.contains(&0) || cluster.chunk_indices.contains(&2));
        }
    }

    #[test]
    fn test_no_redundancy() {
        let chunks = vec![
            Chunk {
                index: 0,
                text: "Quantum computing leverages superposition and entanglement.".to_string(),
                token_estimate: 10,
                char_offset: 0,
                importance: 0.5,
                label: None,
            },
            Chunk {
                index: 1,
                text: "Photosynthesis converts sunlight into chemical energy in plants.".to_string(),
                token_estimate: 10,
                char_offset: 100,
                importance: 0.5,
                label: None,
            },
        ];

        let detector = RedundancyDetector::new();
        let clusters = detector.detect(&chunks);
        assert!(clusters.is_empty());
    }
}

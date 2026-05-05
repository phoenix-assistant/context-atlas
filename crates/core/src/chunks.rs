use serde::{Deserialize, Serialize};

/// A chunk of content within the context
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// Unique index of this chunk
    pub index: usize,
    /// The text content
    pub text: String,
    /// Approximate token count (word-based estimation: ~0.75 tokens per word for English)
    pub token_estimate: usize,
    /// Character offset in original document
    pub char_offset: usize,
    /// Computed importance score (0.0-1.0) from TF-IDF
    pub importance: f64,
    /// Optional section label
    pub label: Option<String>,
}

/// Strategy for splitting context into chunks
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChunkStrategy {
    /// Split by paragraph (double newline)
    Paragraph,
    /// Split by section headers (# markdown headers)
    Section,
    /// Fixed token-count chunks
    FixedSize,
}

pub struct Chunker {
    strategy: ChunkStrategy,
    /// Target chunk size for FixedSize strategy (in estimated tokens)
    target_size: usize,
}

impl Chunker {
    pub fn new(strategy: ChunkStrategy) -> Self {
        Self {
            strategy,
            target_size: 512,
        }
    }

    pub fn with_target_size(mut self, size: usize) -> Self {
        self.target_size = size;
        self
    }

    pub fn chunk(&self, text: &str) -> Vec<Chunk> {
        match self.strategy {
            ChunkStrategy::Paragraph => self.chunk_by_paragraph(text),
            ChunkStrategy::Section => self.chunk_by_section(text),
            ChunkStrategy::FixedSize => self.chunk_fixed_size(text),
        }
    }

    fn chunk_by_paragraph(&self, text: &str) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        let mut offset = 0;

        for (idx, para) in text.split("\n\n").enumerate() {
            let trimmed = para.trim();
            if trimmed.is_empty() {
                offset += para.len() + 2;
                continue;
            }
            let token_est = estimate_tokens(trimmed);
            chunks.push(Chunk {
                index: idx,
                text: trimmed.to_string(),
                token_estimate: token_est,
                char_offset: offset,
                importance: 0.0,
                label: None,
            });
            offset += para.len() + 2;
        }

        // Reindex
        for (i, chunk) in chunks.iter_mut().enumerate() {
            chunk.index = i;
        }
        chunks
    }

    fn chunk_by_section(&self, text: &str) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        let mut current_section = String::new();
        let mut current_label: Option<String> = None;
        let mut section_start = 0;
        let mut offset = 0;

        for line in text.lines() {
            if line.starts_with('#') {
                // Save previous section
                if !current_section.trim().is_empty() {
                    let trimmed = current_section.trim().to_string();
                    chunks.push(Chunk {
                        index: chunks.len(),
                        text: trimmed.clone(),
                        token_estimate: estimate_tokens(&trimmed),
                        char_offset: section_start,
                        importance: 0.0,
                        label: current_label.clone(),
                    });
                }
                current_label = Some(line.trim_start_matches('#').trim().to_string());
                current_section = format!("{}\n", line);
                section_start = offset;
            } else {
                current_section.push_str(line);
                current_section.push('\n');
            }
            offset += line.len() + 1;
        }

        // Last section
        if !current_section.trim().is_empty() {
            let trimmed = current_section.trim().to_string();
            chunks.push(Chunk {
                index: chunks.len(),
                text: trimmed.clone(),
                token_estimate: estimate_tokens(&trimmed),
                char_offset: section_start,
                importance: 0.0,
                label: current_label,
            });
        }

        chunks
    }

    fn chunk_fixed_size(&self, text: &str) -> Vec<Chunk> {
        let words: Vec<&str> = text.split_whitespace().collect();
        let words_per_chunk = (self.target_size as f64 * 0.75).ceil() as usize; // ~0.75 words per token
        let mut chunks = Vec::new();
        let mut offset = 0;

        for (idx, word_chunk) in words.chunks(words_per_chunk).enumerate() {
            let chunk_text = word_chunk.join(" ");
            let token_est = estimate_tokens(&chunk_text);
            chunks.push(Chunk {
                index: idx,
                text: chunk_text,
                token_estimate: token_est,
                char_offset: offset,
                importance: 0.0,
                label: None,
            });
            offset += word_chunk.iter().map(|w| w.len() + 1).sum::<usize>();
        }

        chunks
    }
}

/// Estimate token count from text (rough: ~1.33 tokens per word for English)
pub fn estimate_tokens(text: &str) -> usize {
    let word_count = text.split_whitespace().count();
    ((word_count as f64) * 1.33).ceil() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paragraph_chunking() {
        let text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph.";
        let chunker = Chunker::new(ChunkStrategy::Paragraph);
        let chunks = chunker.chunk(text);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[2].index, 2);
    }

    #[test]
    fn test_section_chunking() {
        let text = "# Intro\nSome text\n\n# Methods\nMore text\n\n# Results\nFinal text";
        let chunker = Chunker::new(ChunkStrategy::Section);
        let chunks = chunker.chunk(text);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].label, Some("Intro".to_string()));
        assert_eq!(chunks[1].label, Some("Methods".to_string()));
    }

    #[test]
    fn test_token_estimation() {
        let text = "The quick brown fox jumps over the lazy dog";
        let tokens = estimate_tokens(text);
        // 9 words * 1.33 ≈ 12
        assert!(tokens >= 11 && tokens <= 13);
    }
}

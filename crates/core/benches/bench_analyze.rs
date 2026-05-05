use criterion::{criterion_group, criterion_main, Criterion, black_box};
use context_atlas_core::{
    AttentionProfile, ChunkStrategy, Chunker, ContextHealthScore, ModelFamily, OptimizeConfig, Optimizer,
};
use context_atlas_core::tfidf::TfIdfScorer;

fn generate_large_context(num_paragraphs: usize) -> String {
    let topics = [
        "The transformer architecture revolutionized natural language processing by introducing self-attention mechanisms that process all positions simultaneously.",
        "Database indexing strategies include B-trees, hash indexes, and bitmap indexes, each optimized for different query patterns and data distributions.",
        "Kubernetes orchestrates containerized workloads across clusters, managing scheduling, scaling, and self-healing of distributed applications.",
        "Gradient descent optimization converges to local minima through iterative parameter updates proportional to the negative gradient of the loss function.",
        "Memory-safe languages like Rust prevent buffer overflows, use-after-free, and data races at compile time through ownership and borrowing rules.",
        "Distributed consensus protocols like Raft and Paxos ensure agreement across nodes despite network partitions and node failures.",
        "Cache invalidation remains one of computing's hardest problems, requiring careful consideration of consistency, staleness, and thundering herds.",
        "Graph neural networks extend deep learning to non-Euclidean domains by aggregating information from neighboring nodes through message passing.",
    ];

    (0..num_paragraphs)
        .map(|i| {
            let topic = topics[i % topics.len()];
            format!("{} (Instance {} with additional context about implementation details, performance characteristics, and edge cases that engineers encounter in production systems.)", topic, i)
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn bench_chunking(c: &mut Criterion) {
    let text = generate_large_context(1000);

    c.bench_function("chunk_1000_paragraphs", |b| {
        b.iter(|| {
            let chunker = Chunker::new(ChunkStrategy::Paragraph);
            black_box(chunker.chunk(&text));
        });
    });
}

fn bench_tfidf(c: &mut Criterion) {
    let text = generate_large_context(500);
    let chunker = Chunker::new(ChunkStrategy::Paragraph);
    let mut chunks = chunker.chunk(&text);

    c.bench_function("tfidf_500_chunks", |b| {
        b.iter(|| {
            TfIdfScorer::score(black_box(&mut chunks.clone()));
        });
    });
}

fn bench_health_score(c: &mut Criterion) {
    let text = generate_large_context(200);
    let chunker = Chunker::new(ChunkStrategy::Paragraph);
    let mut chunks = chunker.chunk(&text);
    TfIdfScorer::score(&mut chunks);
    let profile = AttentionProfile::default_for(ModelFamily::Claude);

    c.bench_function("health_score_200_chunks", |b| {
        b.iter(|| {
            black_box(ContextHealthScore::compute(&chunks, &profile));
        });
    });
}

fn bench_optimize(c: &mut Criterion) {
    let text = generate_large_context(50);
    let chunker = Chunker::new(ChunkStrategy::Paragraph);
    let mut chunks = chunker.chunk(&text);
    TfIdfScorer::score(&mut chunks);
    let profile = AttentionProfile::default_for(ModelFamily::Claude);

    c.bench_function("optimize_50_chunks_fast", |b| {
        b.iter(|| {
            let config = OptimizeConfig::fast();
            let optimizer = Optimizer::new(config);
            black_box(optimizer.optimize(&chunks, &profile));
        });
    });
}

criterion_group!(benches, bench_chunking, bench_tfidf, bench_health_score, bench_optimize);
criterion_main!(benches);

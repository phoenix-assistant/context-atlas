FROM rust:1.78-slim as builder

WORKDIR /app
COPY . .
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/context-atlas /usr/local/bin/context-atlas
COPY profiles/ /usr/local/share/context-atlas/profiles/

ENTRYPOINT ["context-atlas"]
CMD ["--help"]

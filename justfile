run:
  cargo run

release:
  cargo run --release

test:
  cargo test --workspace

check:
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings

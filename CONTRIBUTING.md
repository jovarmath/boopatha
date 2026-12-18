# Contributing

Use a current stable Rust toolchain and check changes from the project root.

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets
cargo test --locked --release --workspace
```

The offline integration test generates a private temporary recording and
checks replay, map export, trajectory accuracy and failure handling. Ignored
diagnostic tests may require local recordings.

For estimator changes include a regression test and report accuracy, coverage
and timing on the same recordings before and after the change. Describe any
configuration changes and which sequences informed tuning. Keep raw recordings,
machine-specific paths, logs and generated maps out of commits.

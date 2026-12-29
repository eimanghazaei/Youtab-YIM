Read [AGENTS.md](AGENTS.md) and the M01 status in [README](README.en.md) first. Continue from the existing code.

# Codex startup instructions

[فارسی](CODEX-START.md) · [English instructions](AGENTS.en.md)

Read the README and every related document. Build a standalone speech and text model in Rust. Work in the designated directory. Ask for the path before changing files if the root is unclear. Inspect Git state, local instructions and the existing structure. Preserve user changes. Do not start a parallel project. Keep build output and local caches within the same project. Do not write to main, publish or deploy.

Start at stage 01. Implement Rust contracts and shared examples for all three languages. Check the manifest at the same time to establish the stage 03 weight prerequisite. If weights are unavailable, continue independent work on text, contracts and validation. Read capability IDs from a versioned registry. Never hard-code an example response as a model prediction.

The first delivery must show that labeled examples convert to valid IR, negation is preserved and no real tool is called. Fixture-based output cannot demonstrate neural understanding. Continue according to the dependencies. After creating the Rust workspace, run `cargo fmt --check`, `cargo check` and relevant tests. For every stage record reproduction commands, changes, actual results, blockers, rollback point and next step. Repeat tests only to resolve a specific failure. Proceed once the stage criteria are met.

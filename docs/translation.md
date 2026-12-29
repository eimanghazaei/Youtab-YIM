# Bilingual updates

[فارسی](translation-FA.md)

Use the base filename for English and add `-FA` before the extension for Persian. Pair the English `LICENSE` with `LICENSE-FA.md`. This policy covers project Markdown, including reports and GitHub templates. Local resources, dependencies, caches, Git internals and build products stay outside the publication list.

1. For a checkbox-only change, run `cargo run --locked --example docs_sync -- sync`. The Rust tool copies states in either direction only when the task order and wording have not changed.
2. For prose changes, translate the affected passages in the same change. Preserve examples, code, identifiers, links, restrictions, values and dates. Inspect both diffs. Translate during active development sessions. No scheduled Codex monitoring or model call runs in CI.
3. After comparing both versions, run `cargo run --locked --example docs_sync -- record`. Commit both documents and `docs/translations.json` together.
4. Run `cargo run --locked --example docs_sync -- check`. CI checks the same inventory on Windows and Linux.

The inventory stores SHA-256 digests with normalized line endings. A one-sided prose edit cannot be recorded over a known pair. Conflicting checkbox changes require reconciliation. Hashes detect changed content. They cannot certify the meaning of a translation. Do not silently overwrite independent changes. No translation service is required by YIM at runtime.

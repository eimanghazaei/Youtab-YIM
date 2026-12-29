# Import reconciliation

[فارسی](import-FA.md)

The source archive was read in place. Its 17 entries were integrated into one root. The local resources directory was excluded from extraction and publication. All 75 inventory SHA-256 values matched before import. No duplicate download was needed.

| File | Reconciliation |
|---|---|
| AGENTS.md, ARCHITECTURE.md, DESIGN-18-FA.md | Existing file hashes matched the ZIP. |
| CODEX-START.md | New opening instruction added. Previous body retained. |
| README.md | Older description of a specification-only package preserved as historical text. New Rust status and weight policy retained. |
| ROADMAP.md | All 13 milestones and acceptance criteria retained inside section 18. Restored the introductory dependency and trilingual evaluation guidance absent from the ZIP. |
| TODO.md | All 26 milestone items retained under the 18-section outline. Restored the requirement to record evidence before marking work done. |

Before implementation, a line comparison found zero missing nonempty lines from the seven ZIP Markdown files. Prior text for the four updated documents was compared against the initial read. Reconstructing the earlier headings and introductions produced the observed 1,950, 1,933, 4,692 and 4,304 byte lengths for CODEX-START, README, ROADMAP and TODO respectively. No pre-import digest exists for those four files. This is a content comparison, not a byte identity claim.

The imported Rust starter, original tests, examples and weights.json remain available at commit 18dbdff. Later commits update code, progress and task checkboxes. The earlier prohibition on publication remains the default unless the owner explicitly requests publication.

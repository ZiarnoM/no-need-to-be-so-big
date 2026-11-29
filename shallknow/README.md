# shallknow/

Code copied from the original ShallKnow repository
(https://github.com/dice-group/ShallKnow, commit `c53f4ab`, `scripts/` folder).
Only the parts needed for the entity-centric paragraph simplification step are kept here.

This directory is **frozen as the reference implementation**. Commit `106954d`
added only run plumbing (CLI input/output, output-dir bookkeeping, Wikipedia
`User-Agent`, CUDA/CPU device and env-based Ollama endpoint); the extraction
logic is unchanged. Our experiment harness lives in `../pipeline/`; see
`../pipeline/README.md` for the differences.

Licence: CC BY 4.0 (see the upstream repository).

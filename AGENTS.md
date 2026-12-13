# Agent Instructions

## Tooling

- Prefer `fd` over `find` for locating files and directories when `fd` is available.
- Prefer `rg` (ripgrep) over `grep` for searching file contents when `rg` is available.
- If either tool is not installed, fall back to `find` / `grep`.

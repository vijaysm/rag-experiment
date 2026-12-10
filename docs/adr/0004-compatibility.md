# ADR 0004: The MCP contract is the integrate tool set; changes are deliberate

Status: accepted 2026-12-10

## Context
`main` at 15b7f74 served `lookup_tool_option` and `lookup_api`; `integrate/moab-focus`
replaced them with `lookup_imoab_function`, `find_imoab_calls`, `lookup_tool`, `list_tools`,
`compare_drivers` and `lookup_api_doc`. `main` was fast forwarded to `integrate/moab-focus`
(aa9ac79) on 2026-12-10.

## Decision
The 13 tools served at aa9ac79 for the shipped domain configs are the contract. The old
names are not kept as aliases. `tests/test_mcp_contract.py` snapshots tool names and
parameter schemas (not descriptions); a change requires regenerating the snapshot with
`KB_UPDATE_CONTRACT=1` and naming the change in the commit message. New capabilities are
added as new tools rather than by changing existing parameters. CLI subcommands and domain
YAML keys follow the same rule.

## Consequences
Fine-tuning data with tool calls (`kb sft-data`) and deployed clients stay valid across
Phase 1. Removing or renaming a tool is a visible, reviewed event.

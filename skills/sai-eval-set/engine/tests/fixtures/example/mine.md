# Mined turns

Settings: evidence tools mcp__law__search, read_file; id pattern set; web tools web_search; drafting tools draft_document; a user's words are used as they are up to 400 characters.

| source | file | sha256 | traces | turns | skipped |
|---|---|---|---|---|---|
| S4 | session-a.json | 1145bd52ea10 | 5 | 5 | none |
| S5 | more.jsonl | 63fb84318a73 | 5 | 4 | no-user-message 1 |
| S6 | turn-1.json | f55a3d47687f | 1 | 1 | none |
| S7 | turn-2.json | 6f9a4bb7872a | 1 | 1 | none |
| S8 | turn-3.json | d7a85856e266 | 1 | 1 | none |
| S9 | turn-4.json | 2508bb79440f | 1 | 1 | none |
| S10 | turn-5.json | 64c2b84af556 | 1 | 1 | none |
| S11 | turn-6.json | f9d83d20437c | 1 | 1 | none |

Turns: 15 in 10 sessions (10 complete). By turn: k=1 10, k=2 2, k=3 1, k=4 1, k=5+ 1.
Flags: clean 14, unaccented 1, web_search 1, drafting 1, failed 1, context 1, attachment 1.
Context and attachment: the user's words came after documents the user selected or attached (the turn's user.context holds that block, masked); sample draws these turns once inputs/corpus_map.csv names each of their documents.
Documents: 2 turns rest on documents the user selected or attached; 2 of 2 documents named in the corpus map.
Masked: address 1, name 1, phone 1, plate 1.
Tools seen: draft_document 1, edit_file 1, execute 1, generate_shared_link 1, mcp__law__get_provision 1, mcp__law__search 3, read_file 6, show_artifact 1, web_search 1, write_file 1, write_todos 1.
Evidence: 7 turns with retrieved ids, 7 with cited ids.
Evidence tools: mcp__law__search 3 calls, 3 with ids kept, 0 ids dropped (neither a reference nor in the corpus map).
Evidence tools: read_file 6 calls, 4 with ids kept, 0 ids dropped (neither a reference nor in the corpus map).
Skipped this run: no-user-message 1.

Next: `sai-evalset list <set> --kind turn` pages the turns, and `show <set> <id>` shows one.

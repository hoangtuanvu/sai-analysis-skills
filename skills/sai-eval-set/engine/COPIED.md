# Copied code

The engine copies, never imports, the code it shares with another skill: a skill is installed by copying its folder
alone. Each row below is a file copied from sai-trace-review's engine at 3f37b1e, with the sha256 its source had then,
its own sha256 now, and what changed. `tests/test_copied.py` holds each file to its row and each source to the sha it
was copied at: a change on either side fails the suite until it is synced, or recorded here with the reason.

| file | from (sai-trace-review at 3f37b1e) | source sha256 | sha256 here | change |
|---|---|---|---|---|
| `sai_evalset/load.py` | `sai_trace/load.py` | 44204a84cc9ff65346b4d19baa115210aa89e7591eff3e81cbd67e4a5817b885 | 44204a84cc9ff65346b4d19baa115210aa89e7591eff3e81cbd67e4a5817b885 | verbatim |
| `sai_evalset/tokens.py` | `sai_trace/tokens.py` | 849dec4eba587ed391eebb25ba1d07d342a4340b10868e92e7fd169932282a49 | 849dec4eba587ed391eebb25ba1d07d342a4340b10868e92e7fd169932282a49 | verbatim |
| `sai_evalset/privacy.py` | `sai_trace/privacy.py` | 6bf644ecf866231144574a743aa9788a4ba6b7d929807468663d7997dba2654a | 6bf644ecf866231144574a743aa9788a4ba6b7d929807468663d7997dba2654a | verbatim |
| `sai_evalset/calls.py` | `sai_trace/calls.py` | 262743345930d50a944c3f13db38d685abd5801b08f8252ca1d6bb92704b1f7c | 9410d0945495fccd38ad977357a674b0409bf7253ddf356c4c23a4ff4567f082 | verbatim, plus `output_text` (output_calls's reading, returning the text), which output_calls now calls; Anthropic `tool_use` and `tool_result` blocks read as tool calls and tool messages |
| `sai_evalset/text.py` | `sai_trace/conversation.py` | 00345cb9d9dd8810a72e96454a1f7f43b0aa503b5b7aef604904396002ad6886 | 3bfe126d9d38ac5bb2fd1312037ea18a1ecec068d7ca31ca1242d60935062b49 | excerpt: PREVIEW, STAMP, TOOL_ERROR, preview, text_of |
| `tests/traces.py` | `tests/traces.py` | 5428d3abd17298da0046b5b086c4ff5a4b108a73383f0f42b79b027d5fa52282 | cab36fb6a2dedc9dd61077c10e28159e69c5eeb2949606e6ef5ef503653ea287 | excerpt: the builders this engine's tests use; CLI runs sai_evalset |
| `tests/test_calls.py` | `tests/test_calls.py` | 65b88076cc8b79061f0542a4be8282a18384fa43f64dff9f098ae035647b4717 | 1a5746b296cda9086e793e27600fd240372c81d028d7a74cfc9d1c45aaf5b0bb | renamed imports; without its last test, which needs the digest and the review's fixtures |
| `tests/test_mask_parity.py` | `tests/test_mask_parity.py` | 8ff716fe1f682a59b40bbacc232522153285ad54e609289ba3f784f0f04913a3 | 661779831743d629a142ca3c70bf78e3d99678fc1704e5f98dd41796cdda98a7 | renamed imports; anatomy's hider inlined (its constant renamed HIDDEN_LABEL: the file has its own HIDDEN); without the `walk_keyed` lines of one test (show isn't copied) |
| `tests/test_inspect_parity.py` | `tests/test_inspect_parity.py` | 1e61025af9d606b8e7591068df80e8683b75b5bb1cd4903c4d1f796f2e827aad | ca79eb05ff6acf8bd31630d34fbbb125a812063622ef35df821cddfc639109fb | renamed imports |
| `tests/test_sources.py` | `tests/test_sources.py` | ca2cb110b11b0402dea3676cca533bea1b8b9190946e01b21d045881c98b77c9 | 7df63a23b5609bb15f9a06d0e724051756297145f908cc88d3565f0c302bb1f7 | adapted: this engine's folder, and the file it must find |
| `tests/test_load.py` | `tests/test_tree.py` | 300f45ec15417185e2891b131a0c83d9b2b47b98183bf989b65dce4b1911aae0 | 6ef8093e8592f6d0f24fae439b32e2c01cf34060511d5f0644145df225e5c77e | excerpt: the loader tests; renamed imports |
| `tests/fixtures/mask/cases.json` | `tests/fixtures/mask/cases.json` | f58f8c15ea8f2d2bf49dc409e0607e2e9c293aa55febde2b4abafd5d0ba361ea | f58f8c15ea8f2d2bf49dc409e0607e2e9c293aa55febde2b4abafd5d0ba361ea | verbatim |
| `tests/fixtures/mask/structured.json` | `tests/fixtures/mask/structured.json` | 3a84902cc9d0304673c992847067b409537cd57bbcf02b93e12244c532ed7c02 | 3a84902cc9d0304673c992847067b409537cd57bbcf02b93e12244c532ed7c02 | verbatim |
| `tests/fixtures/inspect/bad-utf8.json` | `tests/fixtures/inspect/bad-utf8.json` | 143d633408ba86d17060eabdeb01174a6b249be42d9bec9e6cfbbb058b6c255b | 143d633408ba86d17060eabdeb01174a6b249be42d9bec9e6cfbbb058b6c255b | verbatim |
| `tests/fixtures/inspect/bom.json` | `tests/fixtures/inspect/bom.json` | ea0bfb2bcc2c5361adf282c9f5d0c5d2fbdcde810c214eafef33878247a213de | ea0bfb2bcc2c5361adf282c9f5d0c5d2fbdcde810c214eafef33878247a213de | verbatim |
| `tests/fixtures/inspect/data-12.json` | `tests/fixtures/inspect/data-12.json` | 2fe3c78db5dff45420261b1133f553d5c95df24ac4e04711313945115be220df | 2fe3c78db5dff45420261b1133f553d5c95df24ac4e04711313945115be220df | verbatim |
| `tests/fixtures/inspect/empty-data.json` | `tests/fixtures/inspect/empty-data.json` | 02e415e2c23199047d2e7557d3a41c2a13822f5f001ec5b66694b40e415265db | 02e415e2c23199047d2e7557d3a41c2a13822f5f001ec5b66694b40e415265db | verbatim |
| `tests/fixtures/inspect/expected.json` | `tests/fixtures/inspect/expected.json` | f4480545d4165f5dddf9ef247f0d4af237a7fa0319f8b54d0163ca63b0dfec40 | f4480545d4165f5dddf9ef247f0d4af237a7fa0319f8b54d0163ca63b0dfec40 | verbatim |
| `tests/fixtures/inspect/ids-not-objects.json` | `tests/fixtures/inspect/ids-not-objects.json` | 42c164e4859c2bc2460535c1f205ff4db8a9ce276f6ced954bf2e3668c47bd79 | 42c164e4859c2bc2460535c1f205ff4db8a9ce276f6ced954bf2e3668c47bd79 | verbatim |
| `tests/fixtures/inspect/list.json` | `tests/fixtures/inspect/list.json` | e04dfac8f7f16618e044a96badf7080e12b6ba94f30b3c92e34aadf739ed65f5 | e04dfac8f7f16618e044a96badf7080e12b6ba94f30b3c92e34aadf739ed65f5 | verbatim |
| `tests/fixtures/inspect/nan.json` | `tests/fixtures/inspect/nan.json` | 839cebe617915dfb11ad1319fc6fce183d5145aa2c22a9a91e4fd1c4daa1dbf1 | 839cebe617915dfb11ad1319fc6fce183d5145aa2c22a9a91e4fd1c4daa1dbf1 | verbatim |
| `tests/fixtures/inspect/no-observations.json` | `tests/fixtures/inspect/no-observations.json` | c46f4bb6b6600412ae82fc3be1d4d18617ab62083664557a0ae076400e3edf82 | c46f4bb6b6600412ae82fc3be1d4d18617ab62083664557a0ae076400e3edf82 | verbatim |
| `tests/fixtures/inspect/no-starttime.json` | `tests/fixtures/inspect/no-starttime.json` | c678a04bcd006abd5b5f305766cc6a8301adc5bf5129a93fd763c006768469b2 | c678a04bcd006abd5b5f305766cc6a8301adc5bf5129a93fd763c006768469b2 | verbatim |
| `tests/fixtures/inspect/not-json.json` | `tests/fixtures/inspect/not-json.json` | 23790cf84da5ce5aa8d3f1334fd03b9f55f822513916071a7b2c38e78a2cacef | 23790cf84da5ce5aa8d3f1334fd03b9f55f822513916071a7b2c38e78a2cacef | verbatim |
| `tests/fixtures/inspect/single.json` | `tests/fixtures/inspect/single.json` | 10967c1eeb8c9b51c8d1cbb08247fd1502d9ba7711889a31b6c4aaa57318c78c | 10967c1eeb8c9b51c8d1cbb08247fd1502d9ba7711889a31b6c4aaa57318c78c | verbatim |
| `tests/fixtures/inspect/time-bad-day.json` | `tests/fixtures/inspect/time-bad-day.json` | 1c41c979aa2de0e86180f439f23097c4d454c9ad52775112d1397d85e782f0e8 | 1c41c979aa2de0e86180f439f23097c4d454c9ad52775112d1397d85e782f0e8 | verbatim |
| `tests/fixtures/inspect/time-bad-hour.json` | `tests/fixtures/inspect/time-bad-hour.json` | 663c06344321e26650a28056eb4766af60e79f81c2c4332e5b0a29aaf39a63c3 | 663c06344321e26650a28056eb4766af60e79f81c2c4332e5b0a29aaf39a63c3 | verbatim |
| `tests/fixtures/inspect/time-compact.json` | `tests/fixtures/inspect/time-compact.json` | e24c17019d8130ae38edec2a4381723c0025be8ed615732a075129460c25c746 | e24c17019d8130ae38edec2a4381723c0025be8ed615732a075129460c25c746 | verbatim |
| `tests/fixtures/inspect/time-date-only.json` | `tests/fixtures/inspect/time-date-only.json` | 9bdcad41595170415808f060fca75e6436d5e17c15de68e44c9de7ad0a213778 | 9bdcad41595170415808f060fca75e6436d5e17c15de68e44c9de7ad0a213778 | verbatim |
| `tests/fixtures/inspect/time-date-zone.json` | `tests/fixtures/inspect/time-date-zone.json` | d6e083010e5d8a81ac602cce3b98cadced25da7aa479d58ac9908d36a4e10ca4 | d6e083010e5d8a81ac602cce3b98cadced25da7aa479d58ac9908d36a4e10ca4 | verbatim |
| `tests/fixtures/inspect/time-hour-only.json` | `tests/fixtures/inspect/time-hour-only.json` | b313eb7f170e88e3e9c0b5d3e5fdb14e720759f23ddd3fe38e7bc974073b821f | b313eb7f170e88e3e9c0b5d3e5fdb14e720759f23ddd3fe38e7bc974073b821f | verbatim |
| `tests/fixtures/inspect/time-space.json` | `tests/fixtures/inspect/time-space.json` | 3d07aff19fd1f1365b318f0a50553fe1bfdecc131d4a8ba439877ed0bcc2628d | 3d07aff19fd1f1365b318f0a50553fe1bfdecc131d4a8ba439877ed0bcc2628d | verbatim |
| `tests/fixtures/inspect/time-week.json` | `tests/fixtures/inspect/time-week.json` | d35af966cb1ff976f389b45a620c737b80bd625967214a4a0dbdefba49a5c0f5 | d35af966cb1ff976f389b45a620c737b80bd625967214a4a0dbdefba49a5c0f5 | verbatim |

The three rows for `tests/test_mask_parity.py` and `tests/fixtures/mask/*.json` changed on both sides, alike, on 2026-11-29: a provider-shaped literal in them is no longer written whole (two adjacent literals in Python, a `\uXXXX` escape in JSON), so that GitHub's push protection has nothing to block. `scripts/check_provider_literals.py` at the repository's root holds every file to it. The copies are still verbatim where their rows say so.

## Ported code

Code adapted from the author's earlier NVIDIA work, with its tests rewritten here on synthetic data. Where each piece
came from is recorded for NVIDIA's open-source review, outside this repository.

| file | adapted from | change |
|---|---|---|
| `sai_evalset/fold.py` | a golden set's isolation key | adapted: as `fold`, with `strip_marks` beside it |
| `sai_evalset/packs/vn_legal/refs.py` | document ids, Vietnamese text normalisation and document-number parsing | adapted: document ids and provision paths without upload sections or version handles; `normalize_text` and the document-number search and canonicalisation as they are |
| `sai_evalset/packs/vn_legal/detect.py` | telemetry detectors of Vietnamese personal data | adapted: the patterns with the masked part as group `v`, a word boundary before keywords; addresses, names, an e-mail pattern and the amount shield added |
| `sai_evalset/agreement.py` | an evaluation package's rater-agreement statistics | adapted: unweighted κ over labels, and its cluster bootstrap in pure Python with `random.Random` |
| `sai_evalset/sheets.py` | a rating spike's sheet cells | adapted: `normalize_cell` as it is; the formula guard as an XLSX text cell with a quote prefix, where the spike wrote a leading apostrophe into CSV |

"""The code copied from the sai-trace-review engine stays as COPIED.md records it.

Every copy hashes to the sha the record gives for it. Its source in sai-trace-review still hashes to the sha it was copied
at, so a change there is seen, then synced or recorded. And the engine imports nothing from another skill, because a skill
is installed by copying its folder alone.
"""

import hashlib
import re
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
SOURCE_ENGINE = ENGINE.parents[1] / "sai-trace-review" / "engine"
RECORD = ENGINE / "COPIED.md"
# | file | from | source sha256 | sha256 here | change |
ROW = re.compile(r"^\|\s*`?([^|`]+?)`?\s*\|\s*`?([^|`]+?)`?\s*\|\s*([0-9a-f]{64})\s*\|\s*([0-9a-f]{64})\s*\|\s*([^|]+?)\s*\|$")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows() -> list[tuple[str, ...]]:
    rows = [m.groups() for line in RECORD.read_text(encoding="utf-8").splitlines() if (m := ROW.match(line.strip()))]
    assert rows, "COPIED.md records no copied file"
    return rows


def test_copied_files_match_their_record():
    changed = [here for here, _, _, sha_here, _ in _rows() if _sha(ENGINE / here) != sha_here]
    assert not changed, f"copied files changed without COPIED.md saying so: {changed}"


def test_sources_unchanged_since_copied():
    if not SOURCE_ENGINE.is_dir():      # the skill installed on its own, without the repository beside it
        return
    missing = [source for _, source, _, _, _ in _rows() if not (SOURCE_ENGINE / source).is_file()]
    assert not missing, f"COPIED.md names sources that sai-trace-review doesn't hold: {missing}"
    moved = [source for _, source, sha_source, _, _ in _rows() if _sha(SOURCE_ENGINE / source) != sha_source]
    assert not moved, f"sai-trace-review changed these since they were copied (sync them, or record why not): {moved}"


def test_engine_imports_no_other_skill():
    naming = [str(p.relative_to(ENGINE)) for p in (ENGINE / "sai_evalset").rglob("*.py")
              if re.search(r"\bsai_trace\b", p.read_text(encoding="utf-8"))]
    assert not naming, f"the engine names another skill's package: {naming}"

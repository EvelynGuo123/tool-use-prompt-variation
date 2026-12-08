"""Load and validate the small, versioned user-prompt pilot without paid calls."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from bfcl_eval.constants.eval_config import PACKAGE_ROOT


PILOT_DIR = PACKAGE_ROOT.parent / "experiments" / "prompt_pilot"
VARIANTS = ("original", "paraphrase", "information_order", "sentence_structure")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_pilot(path=None):
    path = Path(path) if path is not None else PILOT_DIR / "pilot.json"
    pilot = json.loads(path.read_text(encoding="utf-8"))
    if pilot["schema_version"] != 1 or pilot["category"] != "multi_turn_base":
        raise ValueError("Unsupported pilot schema/category.")
    if set(pilot["variant_definitions"]) != set(VARIANTS):
        raise ValueError("Unexpected pilot variants.")
    sources = {row["id"]: row for row in read_jsonl(
        PACKAGE_ROOT / "data" / "BFCL_v4_multi_turn_base.json"
    )}
    seen = set()
    for task in pilot["tasks"]:
        source_id = task["source_id"]
        if source_id in seen or source_id not in sources:
            raise ValueError(f"Duplicate or unknown source task: {source_id}")
        seen.add(source_id)
        source = sources[source_id]
        turn = task["target_turn"]
        if not isinstance(turn, int) or not 2 <= turn <= len(source["question"]):
            raise ValueError(f"Invalid follow-up turn in {source_id}.")
        messages = source["question"][turn - 1]
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError("The pilot expects one user message in the target turn.")
        original = messages[0]["content"]
        if task["original_user_message"] != original:
            raise ValueError(f"BFCL source text changed for {source_id}; review the pilot.")
        variants = task["variants"]
        if set(variants) != set(VARIANTS) or variants["original"] != original:
            raise ValueError(f"Missing variants or modified baseline in {source_id}.")
        if len(set(variants.values())) != len(VARIANTS):
            raise ValueError(f"Duplicate rewrite in {source_id}.")
        for name, text in variants.items():
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty rewrite: {source_id}/{name}")
            for literal in task["protected_literals"]:
                if literal not in text:
                    raise ValueError(f"Missing literal {literal!r}: {source_id}/{name}")
    return pilot, sources


def build_entries(variant, with_tools=False, path=None, utf8_inputs=False):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown pilot variant: {variant}")
    pilot, sources = load_pilot(path)
    if with_tools and not utf8_inputs:
        from bfcl_eval.utils import load_dataset_entry
        sources = {entry["id"]: entry for entry in load_dataset_entry("multi_turn_base")}
    entries = []
    for task in pilot["tasks"]:
        entry = deepcopy(sources[task["source_id"]])
        if with_tools and utf8_inputs:
            from bfcl_eval.constants.executable_backend_config import (
                MULTI_TURN_FUNC_DOC_FILE_MAPPING,
            )
            entry["function"] = []
            for class_name in entry["involved_classes"]:
                entry["function"].extend(read_jsonl(
                    PACKAGE_ROOT / "data/multi_turn_func_doc"
                    / MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name]
                ))
        entry["question"][task["target_turn"] - 1][0]["content"] = task["variants"][variant]
        entries.append(entry)
    return entries


def pilot_fingerprint(path=None):
    path = Path(path) if path is not None else PILOT_DIR / "pilot.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_datasets(path=None):
    """Write full task records for inspection; no tools or answers are added."""
    folder = Path(path).parent if path is not None else PILOT_DIR
    for variant in VARIANTS:
        entries = build_entries(variant, path=path)
        text = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)
        (folder / f"tasks_{variant}.jsonl").write_text(text, encoding="utf-8")

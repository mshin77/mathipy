import json
from pathlib import Path

from mathipy import __version__, visual

fixtures_dir = Path(__file__).parent / "data" / "fixtures"


def codebook():
    return {
        "mathipy_version": __version__,
        "types": visual.visual_models,
        "definitions": visual.visual_model_definitions,
        "subtypes": visual.visual_subtypes,
        "groups": visual.visual_model_groups,
        "ccssm": visual.visual_model_ccssm,
    }


def fixtures():
    files = sorted(fixtures_dir.glob("*.json"))
    return {file.stem: json.loads(file.read_text(encoding="utf-8")) for file in files}


def export_codebook(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(codebook(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def export_fixtures(folder):
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for rule, content in fixtures().items():
        file = target / f"{rule}.json"
        file.write_text(json.dumps({**content, "mathipy_version": __version__}, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        written.append(file)
    return written

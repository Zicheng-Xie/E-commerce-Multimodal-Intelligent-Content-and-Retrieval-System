"""Activate a sealed guard recipe and record the basis for adoption."""

from pathlib import Path

from multimodal_ecommerce.dress_guard_fresh import _finalized, _stage, _verified_selection
from multimodal_ecommerce.dress_guard_study import GuardFreshInference, GuardStudy
from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.segmentation import sha256_file


CURRENT_GUARD = Path("configs/module3_selected_guard.json")
PRECISION_CHECK = "new_candidate_precision"

def _adoption(formal, confirmation, explicit):
    if formal is None or confirmation is None:
        raise ValueError("A guarded default requires both completed validation seals")
    result = dict(basis="sealed_validation", formal_images=5000, confirmation_images=1000,
                  protected_metrics_exact=True, test_used=False)
    if explicit:
        failures = {key for key, passed in confirmation.get("checks", {}).items() if not passed}
        if (not formal["passed"] or confirmation["passed"] or failures != {PRECISION_CHECK}
                or not 0 <= confirmation["incremental_precision"] < .8):
            raise ValueError("Explicit acceptance applies only to the independent precision shortfall")
        result.update(basis="explicit_user_acceptance", previous_default="v4",
                      automatic_gate_passed=False, failed_check=PRECISION_CHECK,
                      confirmation_precision=confirmation["incremental_precision"],
                      required_confirmation_precision=.8)
    elif not formal["passed"] or not confirmation["passed"]:
        raise ValueError("A guarded default requires both sealed validation passes")
    return result


def _evidence_paths(study):
    yield study.root / "decision.json"
    for split in ("formal", "confirmation"):
        folder = study.root / "evaluation" / split
        for name in ("seal.json", "gates.json"):
            yield folder / name


def publish_guard(study, selection, path=CURRENT_GUARD, *, explicit_user_acceptance=False):
    _verified_selection(study, study.root, selection)
    gates = []
    for split in ("formal", "confirmation"):
        stage, identity = _stage(study, study.root, selection, split, prepare=False)
        gates.append(_finalized(study, study.root, stage, identity))
    adoption = _adoption(*gates, explicit_user_acceptance)
    evidence = {str(file): sha256_file(file) for file in _evidence_paths(study)}
    entry = dict(schema_version=1, kind="module3_dress_guard", study=str(study.root),
                 config=str(study.config_path), selected_candidate=selection["winner"], evidence=evidence,
                 adoption=adoption)
    if path.exists() and read(path) != entry:
        raise ValueError("The requested guarded default differs from the existing release")
    if not path.exists():
        atomic_json(path, entry)
    return entry


def load_guard_release(path=CURRENT_GUARD):
    release = read(path)
    if release.get("kind") != "module3_dress_guard" or release.get("schema_version") != 1:
        raise ValueError("Invalid guarded release")
    study = GuardStudy(release["study"], release["config"])
    if set(release["evidence"]) != {str(file) for file in _evidence_paths(study)}:
        raise ValueError("Guarded release lacks complete validation evidence")
    for filename, expected in release["evidence"].items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError("Guarded release evidence changed: " + filename)
    decision = read(study.root / "decision.json")
    _verified_selection(study, study.root, decision)
    if decision["winner"] != release["selected_candidate"]:
        raise ValueError("Guarded release points at the wrong candidate")
    gates = [read(study.root / "evaluation" / split / "gates.json")[decision["winner"]]
             for split in ("formal", "confirmation")]
    detail = release["adoption"]
    if detail != _adoption(*gates, detail.get("basis") == "explicit_user_acceptance"):
        raise ValueError("Guarded release adoption does not match the sealed outcomes")
    return release, study, decision


class CurrentGuardPredictor:
    def __init__(self, path=CURRENT_GUARD):
        self.release, study, decision = load_guard_release(path)
        self.infer = GuardFreshInference(study, decision)

    def predict(self, path):
        _, _, candidate, record = self.infer(path)
        return candidate, record

    def close(self):
        self.infer.close()

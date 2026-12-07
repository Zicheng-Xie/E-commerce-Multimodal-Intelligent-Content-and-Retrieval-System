"""Run or resume protected dress supplement development and independent verification."""

import argparse
from pathlib import Path

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_study import Study, development, train, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "resume", "develop", "worker", "report", "status"))
    parser.add_argument("--config", type=Path, default=Path("configs/module3_dress_protected_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/module3_dress_protected_v1"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--split", choices=("formal", "confirmation"))
    args = parser.parse_args()
    if args.command == "worker":
        from multimodal_ecommerce.dress_protected_runtime import fresh_worker
        fresh_worker(args.output, args.config, args.split, args.shard, args.workers)
        return
    study = Study(args.output, args.config)
    if args.command == "status":
        for name in ("train_features", "development_features", "fresh/formal", "fresh/confirmation"):
            print(name, sum(1 for p in (study.root / name).glob("*.json") if p.is_file()))
        for name in ("decision.json", "result.json"):
            path = study.root / name
            if path.exists():
                result = read(path)
                print(name, {k: v for k, v in result.items() if k != "evidence"})
        return
    if args.command == "report":
        write_report(study)
        return

    from module3_grounded_prompt import exclusive
    from multimodal_ecommerce.dress_visual_verifier import FrozenCropEncoder
    with exclusive(study.root / "locks/queue"):
        protocol = study.freeze()
        encoder = FrozenCropEncoder(study.config["visual_checkpoint"], backend=study.config["visual_backend"])
        training, verifiers = train(study, encoder, protocol)
        decision = development(study, encoder, protocol, training, verifiers)
        del encoder, verifiers
        write_report(study)
        print("DEVELOPMENT_DECISION", decision["winner"], flush=True)
        if args.command == "develop":
            return
        evidence = dict(candidate=decision["winner"], default="v4", formal_images=0,
                        confirmation_images=0, test_used=False)
        if not decision["winner"]:
            status = "development_gate_failed"
        else:
            from multimodal_ecommerce.dress_protected_runtime import run_fresh
            formal = run_fresh(study, protocol, decision, "formal")
            evidence["formal_images"] = 5000
            if formal["passed"]:
                confirmation = run_fresh(study, protocol, decision, "confirmation")
                evidence["confirmation_images"] = 1000
                status = "confirmed_release_candidate" if confirmation["passed"] else "confirmation_gate_failed"
            else:
                status = "formal_gate_failed"
        atomic_json(study.root / "result.json", dict(status=status, **evidence))
        write_report(study)
        print("FINAL", status, flush=True)


if __name__ == "__main__":
    main()

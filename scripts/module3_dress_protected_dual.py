"""Run or resume dual crop-verifier agreement on v4 predictions."""

import argparse
from pathlib import Path

from multimodal_ecommerce.dress_inference import atomic_json, read
from multimodal_ecommerce.dress_protected_dual_study import DualStudy, development_dual
from multimodal_ecommerce.dress_protected_study import write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("develop", "run", "resume", "worker", "status", "report"))
    parser.add_argument("--config", type=Path, default=Path("configs/module3_dress_protected_dual_v3.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/module3_dress_protected_dual_v3"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--split", choices=("formal", "confirmation"))
    args = parser.parse_args()
    if args.command == "worker":
        from multimodal_ecommerce.dress_protected_dual_runtime import fresh_worker
        fresh_worker(args.output, args.config, args.split, args.shard, args.workers)
        return
    study = DualStudy(args.output, args.config)
    if args.command == "status":
        for split in ("formal", "confirmation"):
            print(split, len(list((study.root / "fresh" / split).glob("*.json"))))
        for name in ("decision.json", "result.json"):
            if (study.root / name).exists():
                print(name, {k: v for k, v in read(study.root / name).items() if k != "evidence"})
        return
    if args.command == "report":
        write_report(study)
        return
    from module3_grounded_prompt import exclusive
    with exclusive(study.root / "locks/queue"):
        identity = study.freeze()
        decision = development_dual(study, identity)
        write_report(study)
        print("DEVELOPMENT_DECISION", decision["winner"], flush=True)
        if args.command == "develop":
            return
        result = dict(candidate=decision["winner"], default="v4", formal_images=0,
                      confirmation_images=0, test_used=False)
        status = "development_gate_failed"
        if decision["winner"]:
            from multimodal_ecommerce.dress_protected_dual_runtime import run_fresh
            result["formal_images"] = 5000
            formal = run_fresh(study, identity, decision, "formal")
            write_report(study)
            status = "formal_gate_failed"
            if formal["passed"]:
                result["confirmation_images"] = 1000
                confirmation = run_fresh(study, identity, decision, "confirmation")
                status = "confirmed_release_candidate" if confirmation["passed"] else "confirmation_gate_failed"
        atomic_json(study.root / "result.json", dict(status=status, **result))
        write_report(study)
        print("FINAL", status, flush=True)


if __name__ == "__main__":
    main()

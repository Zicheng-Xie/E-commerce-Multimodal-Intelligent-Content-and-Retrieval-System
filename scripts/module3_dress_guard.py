"""Run and resume Module 3's protected dress candidate."""

import argparse
from pathlib import Path

from multimodal_ecommerce.dress_guard_study import GuardStudy, develop
from multimodal_ecommerce.dress_inference import atomic_json, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("local", "develop", "run", "worker", "status", "report"))
    p.add_argument("--config", type=Path, default=Path("configs/module3_dress_guard_v1.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/module3_dress_guard_v1"))
    p.add_argument("--split", choices=("formal", "confirmation"))
    p.add_argument("--shard", type=int)
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    output = args.output
    if args.command == "status":
        for name in ("decision.json", "result.json"):
            if (output / name).is_file():
                print(name, {k: v for k, v in read(output / name).items() if k != "evidence"})
        for split in ("formal", "confirmation"):
            print(split, len(list((output / "fresh" / split).glob("*.json"))))
        return
    study = GuardStudy(output, args.config)
    decision_path = output / "decision.json"
    if args.command == "report":
        from multimodal_ecommerce.dress_guard_report import write_guard_report

        write_guard_report(study)
        return
    if args.command == "worker":
        from multimodal_ecommerce.dress_guard_fresh import fresh_worker

        fresh_worker(study, output, read(decision_path), args.split, args.shard, args.workers)
        return
    if args.command == "local":
        print(develop(study, local_only=True), flush=True)
        return
    from module3_grounded_prompt import exclusive

    output.mkdir(parents=True, exist_ok=True)
    with exclusive(output / "locks/coordinator"):
        decision = read(decision_path) if decision_path.exists() else develop(study)
        print("DEVELOPMENT_WINNER", decision["winner"], flush=True)
        from multimodal_ecommerce.dress_guard_report import write_guard_report

        write_guard_report(study)
        if args.command == "develop":
            return
        result = dict(default="v4", candidate=decision["winner"],
                      formal_images=0, confirmation_images=0, test_used=False)
        status = "development_gate_failed"
        if decision["winner"]:
            from multimodal_ecommerce.dress_guard_fresh import run_stage

            formal = run_stage(study, output, decision, "formal")
            result["formal_images"] = 5000
            status = "formal_gate_failed"
            print("FORMAL_GATE", formal["passed"], formal["deltas_vs_dual"], flush=True)
            if formal["passed"]:
                confirmation = run_stage(study, output, decision, "confirmation")
                result["confirmation_images"] = 1000
                status = "confirmed" if confirmation["passed"] else "confirmation_gate_failed"
                if confirmation["passed"]:
                    from multimodal_ecommerce.dress_guard_release import publish_guard

                    publish_guard(study, decision)
                    result["default"] = "dress_guard_v1"
        atomic_json(output / "result.json", dict(result, status=status))
        write_guard_report(study)
        print("FINAL", status, flush=True)


if __name__ == "__main__":
    main()

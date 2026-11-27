import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from multimodal_ecommerce.grounded_prompt import (
    PromptGroundedPredictor, prompt_spec, phrase_slots, phrase_scores,
    select_confirmation, candidate_gate, select_winner, assert_parity,
)
from multimodal_ecommerce.grounded_segmentation import (
    ALIASES, PROMPT, alias_token_indices, choose_alias_scores,
    load_prediction, save_prediction, digest, dump,
)
import module3_grounded_prompt as runner


class WordTokenizer:
    def __call__(self, text, **kwargs):
        import re
        spans=[m.span() for m in re.finditer(r"[a-z]+|\.",text)]
        return dict(input_ids=list(range(len(spans)+2)),offset_mapping=[(0,0)]+spans+[(0,0)])


def metrics(ap=.30, ap50=.50):
    return dict(mask_map=ap,mask_ap50=ap50,
                per_class={str(c):dict(ap=ap,ap50=ap50) for c in (1,2,3)})


RULES=dict(minimum_ap_gain=.01,minimum_ap50_gain=0.,maximum_class_drop=.02)


def test_baseline_prompt_slots_and_scoring_match_historical():
    t=WordTokenizer()
    prompt,slots,_=phrase_slots(t,ALIASES,256)
    assert prompt==PROMPT
    assert slots==alias_token_indices(t)
    logits=torch.linspace(-2,2,3*256).reshape(3,256)
    for a,b in zip(phrase_scores(logits,slots,ALIASES),choose_alias_scores(logits,slots)):
        assert torch.equal(a,b)


def test_multiword_repeated_words_are_distinct_spans():
    aliases=[("short sleeve top",1),("long sleeve top",1),("short sleeve dress",3)]
    prompt,slots,_=phrase_slots(WordTokenizer(),aliases,256)
    assert len(set(j for ids in slots for j in ids))==9
    assert all(len(ids)==3 for ids in slots)
    logits=torch.full((2,256),-20.)
    logits[0,slots[2][-1]]=2
    scores,labels,index,_=phrase_scores(logits,slots,aliases)
    assert labels[0]==3 and index[0]==2


@pytest.mark.parametrize("aliases",[[],[("",1)],[("Shirt",1)],[("shirt.",1)],[(" shirt",1)],[("shirt",4)],[("shirt",True)],[("shirt",1),("shirt",2)]])
def test_invalid_prompt_mapping(aliases):
    with pytest.raises(ValueError): prompt_spec(aliases)


def test_truncation_and_missing_spans_rejected():
    with pytest.raises(ValueError,match="limit"):
        phrase_slots(WordTokenizer(),[("shirt",1)],2)
    class Bad(WordTokenizer):
        def __call__(self,text,**kwargs):
            encoded=super().__call__(text,**kwargs)
            encoded["offset_mapping"][1]=(0,2)
            return encoded
    with pytest.raises(ValueError,match="span"):
        phrase_slots(Bad(),[("shirt",1)],256)
    with pytest.raises(ValueError,match="truncated"):
        phrase_scores(torch.zeros(1,2),[[2]],[("shirt",1)])


def test_predictor_has_image_only_entry_and_no_global_mutation():
    assert list(inspect.signature(PromptGroundedPredictor.predict).parameters)==["self","image_path"]
    before=copy.deepcopy(ALIASES)
    phrase_slots(WordTokenizer(),[("tank top",1),("pants",2),("dress",3)],256)
    assert ALIASES==before


def rows(n=30):
    return [dict(image_id=f"validation/{i:06}",split="validation",objects=[dict(category_id=c) for c in (1,8,10)]) for i in range(n)]


def test_confirmation_deterministic_excludes_history_and_test():
    pool=rows()
    excluded={r["image_id"] for r in pool[:8]}
    pool.append(dict(image_id="test/001",split="test",objects=[]))
    chosen=select_confirmation(pool,excluded,10)
    assert chosen==select_confirmation(reversed(pool),excluded,10)
    assert not {r["image_id"] for r in chosen}&excluded
    assert all(r["split"]=="validation" for r in chosen)
    assert all(len(r["objects"])==3 for r in chosen)


def test_confirmation_missing_classes_or_insufficient_not_replaced():
    with pytest.raises(ValueError): select_confirmation(rows(3),set(),5)
    bad=rows(3)
    for r in bad: r["objects"]=[dict(category_id=1)]
    with pytest.raises(ValueError,match="lacks"): select_confirmation(bad,set(),3)


def test_gate_exact_boundaries_and_no_rounding():
    b,c=metrics(),metrics(.31,.50)
    c["per_class"]["1"]["ap"]=b["per_class"]["1"]["ap"]-.02
    assert candidate_gate(b,c,RULES)["passed"]
    c["mask_map"]=np.nextafter(.31,0)
    assert not candidate_gate(b,c,RULES)["passed"]
    c["mask_map"]=.31
    c["mask_ap50"]=np.nextafter(.50,0)
    assert not candidate_gate(b,c,RULES)["passed"]


def test_gate_class_protection_and_tie_breaks():
    b=metrics()
    c=metrics(.32,.52)
    c["per_class"]["2"]["ap50"]=.479
    assert "class_2_ap50_drop" in candidate_gate(b,c,RULES)["reasons"]
    assert select_winner(b,{"B2":metrics(.32,.52),"B1":metrics(.32,.52)},RULES)["winner"]=="B1"
    assert select_winner(b,{"B1":metrics(.32,.51),"B2":metrics(.32,.52)},RULES)["winner"]=="B2"
    assert select_winner(b,{"B1":metrics(.30,.6),"B2":metrics(.29,.7)},RULES)["winner"] is None


def prediction(n=2):
    return dict(labels=np.array([1,2][:n],dtype=np.int64),
                masks=np.ones((n,5,7),bool), boxes=np.tile([0,0,3,4],(n,1)).astype("float32"),
                scores=np.full(n,.8,dtype="float32"),alias_indices=np.arange(n),
                alias_scores=np.ones((n,10),dtype="float32"),sam_quality=np.ones(n,dtype="float32"),
                leaf_category_ids=np.full(n,-1,dtype=np.int64))


@pytest.mark.parametrize("n",[0,2])
def test_parity_empty_multi_and_lossless_storage(tmp_path,n):
    p=prediction(n)
    f=tmp_path/"prediction.npz"
    save_prediction(f,p,(5,7))
    assert_parity(load_prediction(f),p)
    if n:
        wrong=copy.deepcopy(p)
        wrong["boxes"][0,0]=.01
        with pytest.raises(ValueError): assert_parity(wrong,p)


def test_corrupt_frozen_json_and_changed_prompt_refused(tmp_path):
    path=tmp_path/"protocol.json"
    runner.immutable_json(path,{"prompt":"shirt."})
    runner.immutable_json(path,{"prompt":"shirt."})
    with pytest.raises(ValueError): runner.immutable_json(path,{"prompt":"blouse."})


def test_test_rows_rejected_before_loading_files():
    with pytest.raises(ValueError,match="validation"):
        runner.check_rows([dict(split="test")])


def test_resume_and_prompt_identity(tmp_path,monkeypatch):
    manifest=tmp_path/"manifest.jsonl"
    row=dict(image_id="validation/1",split="validation",image_path="pixels-only.jpg",width=7,height=5,
             image_sha256="image",annotation_sha256="annotation")
    manifest.write_text(json.dumps(row)+"\n")
    spec=dict(base_config={},config={"candidates":{"B1":[["shirt",1],["pants",2],["dress",3]]}})
    monkeypatch.setattr(runner,"check_rows",lambda rows:None)
    monkeypatch.setattr(runner,"prediction_identity",lambda s,m,c:dict(candidate=c,prompt=s["config"]["candidates"][c]))
    calls=[]
    class Fake:
        def __init__(self,*args): pass
        def predict(self,image_path):
            calls.append(image_path)
            return prediction(),dict(total_seconds=.1,detection_seconds=.05,segmentation_seconds=.05)
    target=tmp_path/"run"
    runner.predict(spec,manifest,target,"B1",Fake)
    runner.predict(spec,manifest,target,"B1",Fake)
    assert calls==["pixels-only.jpg"]
    spec["config"]["candidates"]["B1"][0][0]="blouse"
    with pytest.raises(ValueError,match="Frozen"):
        runner.predict(spec,manifest,target,"B1",Fake)


def test_no_candidate_never_starts_confirmation(tmp_path,monkeypatch):
    spec=dict(config={"historical_run":"history","historical_evaluation":"evaluation","rules":RULES})
    monkeypatch.setattr(runner,"verify_prepared",lambda *args:spec)
    monkeypatch.setattr(runner,"parity",lambda *args:None)
    monkeypatch.setattr(runner,"report",lambda *args:None)
    monkeypatch.setattr(runner,"compare_cases",lambda *args:None)
    monkeypatch.setattr(runner,"read",lambda p:metrics())
    monkeypatch.setattr(runner,"evaluate_cached",lambda *args:metrics())
    calls=[]
    monkeypatch.setattr(runner,"predict",lambda s,m,p,c:calls.append((str(m),c)))
    (tmp_path/"protocol.json").write_text("{}")
    runner.run(Path("config"),tmp_path)
    assert [c for _,c in calls]==["B1","B2"]
    assert not any("confirmation" in m for m,_ in calls)
    assert json.loads((tmp_path/"summary.json").read_text())["status"]=="completed_no_candidate"


def test_interrupted_prediction_resumes_only_uncommitted_image(tmp_path,monkeypatch):
    manifest=tmp_path/"manifest.jsonl"
    records=[dict(image_id=f"validation/{i}",split="validation",image_path=f"image-{i}.jpg",
                  width=7,height=5,image_sha256=f"image-{i}",annotation_sha256=f"annotation-{i}") for i in range(2)]
    manifest.write_text("".join(json.dumps(r)+"\n" for r in records))
    spec=dict(base_config={},config={"candidates":{"B1":[["shirt",1],["pants",2],["dress",3]]}})
    monkeypatch.setattr(runner,"check_rows",lambda rows:None)
    monkeypatch.setattr(runner,"prediction_identity",lambda *args:dict(prompt="frozen"))
    calls=[]
    class Interrupted:
        def __init__(self,*args): pass
        def predict(self,path):
            calls.append(path)
            if path=="image-1.jpg": raise RuntimeError("interrupted")
            return prediction(),dict(total_seconds=.1,detection_seconds=.05,segmentation_seconds=.05)
    target=tmp_path/"run"
    with pytest.raises(RuntimeError): runner.predict(spec,manifest,target,"B1",Interrupted)
    assert json.loads((target/"progress.json").read_text())["status"]=="failed"
    assert not (target/"run_summary.json").exists()
    class Resumed(Interrupted):
        def predict(self,path):
            calls.append(path)
            return prediction(),dict(total_seconds=.1,detection_seconds=.05,segmentation_seconds=.05)
    runner.predict(spec,manifest,target,"B1",Resumed)
    assert calls==["image-0.jpg","image-1.jpg","image-1.jpg"]
    assert json.loads((target/"run_summary.json").read_text())["processed_images"]==2


@pytest.mark.parametrize("confirmation_passed",[True,False])
def test_only_winner_is_confirmed_once_no_runner_up(tmp_path,monkeypatch,confirmation_passed):
    spec=dict(config={"historical_run":"history","historical_evaluation":"evaluation","rules":RULES})
    monkeypatch.setattr(runner,"verify_prepared",lambda *args:spec)
    monkeypatch.setattr(runner,"parity",lambda *args:None)
    monkeypatch.setattr(runner,"report",lambda *args:None)
    monkeypatch.setattr(runner,"compare_cases",lambda *args:None)
    monkeypatch.setattr(runner,"read",lambda p:metrics())
    def evaluated(manifest,predictions,target):
        if target.name=="B0_evaluation": return metrics()
        if "confirmation" in target.parts:
            return metrics(.32,.52) if confirmation_passed else metrics(.29,.49)
        return metrics(.32,.52) if target.name=="B1_evaluation" else metrics(.31,.51)
    monkeypatch.setattr(runner,"evaluate_cached",evaluated)
    calls=[]
    monkeypatch.setattr(runner,"predict",lambda s,m,p,c:calls.append((m.parent.name,m.name,c)))
    (tmp_path/"protocol.json").write_text("{}")
    runner.run(Path("config"),tmp_path)
    assert [(name,c) for _,name,c in calls]==[("development.jsonl","B1"),("development.jsonl","B2"),
                                                 ("confirmation.jsonl","B0"),("confirmation.jsonl","B1")]
    result=json.loads((tmp_path/"summary.json").read_text())
    assert result["default_candidate"]==("B1" if confirmation_passed else "B0")
    assert result["status"]==("completed_confirmed" if confirmation_passed else "completed_not_confirmed")

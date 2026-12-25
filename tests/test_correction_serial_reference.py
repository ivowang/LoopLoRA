import copy
import unittest

import torch

from experiments.loop_correction.deploy import fold


class SerialReference(unittest.TestCase):
    def test_raw_plain_adapter_has_one_identical_projection_at_all_depths(self):
        from experiments.loop_correction.serial_reference import as_plain
        raw = {f"core.{i}.{p}_proj":{"all":{"branches":[
            dict(a=torch.randn(8,2048),b=torch.randn(2048,8))]}} for i in range(24) for p in ("q","v")}
        plain = as_plain(raw)
        self.assertEqual(tuple(plain["c"].shape), (48,4,8))
        self.assertEqual(plain["c"].count_nonzero().item(), 0)
        # Compare both code paths on small tensors with nonzero factors.
        key = next(iter(raw))
        branch = raw[key]["all"]["branches"][0]
        branch.update(a=branch["a"][:,:7], b=branch["b"][:5])
        w = torch.randn(5,7).bfloat16()
        ref = fold(w,raw,key,"mixed",4)
        observed = fold(w,plain,key,"plain",4)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(ref,observed,strict=True)))
        with self.assertRaises(ValueError):
            as_plain(raw)

    def test_batch_binding_checks_order_size_and_tokens_but_allows_numerical_drift(self):
        from experiments.loop_correction.serial_reference import batches
        original = [dict(g=i,batch=str(i),rows=16,tokens=700,micro=1,ce=.3) for i in range(1,5)]
        digest = batches(original)
        self.assertEqual(batches([dict(r,ce=.32) for r in original]),digest)
        for key in ("batch","tokens","micro","rows"):
            alt = copy.deepcopy(original)
            alt[1][key] = 1234
            self.assertNotEqual(batches(alt),digest)
        with self.assertRaises(ValueError):
            batches(original[::-1])

    def test_archived_reference_checks_method_decoder_weights_and_schedule(self):
        from experiments.loop_correction.serial_reference import validate, batches
        steps = [dict(g=1, batch="abc", rows=16, tokens=2, micro=1, ce=1.2,norm=2.3)]
        tr = dict(signature="training",configuration=dict(schedule="ordered",dependencies="deps"),steps=steps)
        cells = [dict(method="ours",k=k,j=j,model="x",projection="z",decoder="v",
                      ids="ids",prompts="prompts",task="t"+str(j),cap=24,hardware="A800")
                 for k in [1,2] for j in [1,2]]
        lab = dict(tag="ouro-crg",n=64000,engine="vllm",decoders={"v":1},names=["t1","t2"],entries=cells)
        ref = dict(lab,entries=[dict(x,method="plain",model=str(x["k"]),projection=str(x["k"])) for x in cells],
                   evidence=dict(signature="training",schedule="ordered",models=["1","2"],batches=batches(steps),
                                 steps=1,candidate_ce=1.2,candidate_norm=2.3,dependencies="deps"))
        validate(tr,lab,ref)
        fields = {"entries":["method","decoder","model","projection","cap","hardware","ids","prompts","task"],
                  "evidence":["schedule","signature","batches","candidate_ce","candidate_norm","steps","dependencies"]}
        for branch,keys in fields.items():
            for key in keys:
                with self.subTest(field=key),self.assertRaises(ValueError):
                    wrong = copy.deepcopy(ref)
                    obj = wrong[branch][0] if branch=="entries" else wrong[branch]
                    obj[key] = "wrong"
                    validate(tr,lab,wrong)

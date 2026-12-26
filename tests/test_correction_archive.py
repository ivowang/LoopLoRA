import tempfile
from pathlib import Path
import unittest

import torch

from experiments.loop_correction.archive import split_prediction, save_gz, read_gz, guard_frames


class Archive(unittest.TestCase):
    def test_first_label_uses_one_exact_token_and_counts_immediate_eos(self):
        from experiments.loop_correction.archive import choice_flags
        ids = {"A":12,"B":13,"C":14}
        self.assertEqual(choice_flags(ids,0,"A",[12,0]),dict(choice=1,first_right=1,stopped=1))
        self.assertEqual(choice_flags(ids,0,"A",[12,33,0]),dict(choice=1,first_right=1,stopped=0))
        self.assertEqual(choice_flags(ids,0,"A",[14,0]),dict(choice=3,first_right=0,stopped=1))
        self.assertEqual(choice_flags(ids,0,"A",[19,12,0]),dict(choice=0,first_right=0,stopped=0))
        self.assertEqual(choice_flags(ids,0,"A",[0]),dict(choice=0,first_right=0,stopped=0))
        for ids2,eos,gold,tokens in [(ids,0,"D",[12]),(ids,12,"A",[12]),(ids,0,"A",[]),
                                    (dict(ids,C=13),0,"A",[12]),(ids,0,"A",[12,0,23])]:
            with self.assertRaises(ValueError):
                choice_flags(ids2,eos,gold,tokens)

    def test_matrix_copy_masks_treat_identity_targets_separately(self):
        from experiments.loop_correction.archive import identity_flags
        sample = dict(metadata=dict(matrix=[[0,1],[1,1]]))
        self.assertEqual(identity_flags("binary_matrix",sample,"0 1\n1 1"),
                         dict(identity_target=0,identity_output=1))
        self.assertEqual(identity_flags("binary_matrix",sample,"0 1\n1 2"),
                         dict(identity_target=0,identity_output=0))
        sample["metadata"]["num_rotations"]=4
        self.assertEqual(identity_flags("rotate_matrix",sample,"[[0,1],[1,1]]"),
                         dict(identity_target=1,identity_output=1))
        self.assertEqual(identity_flags("FOMC",{},""),{})

    def test_cloud_requires_verified_run_with_same_trajectory(self):
        from experiments.loop_correction.archive import cloud_receipt
        start = dict(signature="sha",project="loora",name="ours-ouro-crg-64k",
                     id="looplora_123",url="https://swanlab.cn/@ziyiwang/loora/runs/looplora_123",records=2)
        done = dict(signature="sha",project="loora",name=start["name"],run_id="looplora_123",
                    metrics=4,scalars=7,state="FINISHED")
        self.assertEqual(cloud_receipt(start,done,"sha",start["name"])["scalars"],7)
        with self.assertRaises(ValueError):
            cloud_receipt(start,dict(done,scalars=0),"sha",start["name"])
        with self.assertRaises(ValueError):
            cloud_receipt(start,done,"different",start["name"])

    def test_peer_count_and_first_step_checks(self):
        from experiments.loop_correction.archive import ordered_evidence
        hr = dict(ordered_sha="sig",ordered_pair="3+0",ordered_start=True,ordered_check=True,
                  peer_micro=0,g=249,stage=3,micro=1)
        a = dict(hr,ordered_start=False,g=250,peer_micro=2,micro=5)
        b = dict(a,g=251,ordered_check=False)
        self.assertEqual(ordered_evidence([hr,a,b],"sig")["checks"],[249,250])
        for bad in [dict(a,ordered_check=False),dict(a,peer_micro=3),dict(a,ordered_sha="other"),
                    dict(a,ordered_pair="3+3")]:
            with self.assertRaises(ValueError):
                ordered_evidence([hr,bad],"sig")
        with self.assertRaises(ValueError):
            ordered_evidence([hr,dict(a,g=251,ordered_check=False)],"sig")

    def test_counts_of_distinct_rows_handle_epoch_boundaries(self):
        from experiments.loop_correction.archive import first_appearances
        batches = [[(1,0),(1,1)],[(1,2),(1,2),(1,1)],[(1,0),(1,1)]]
        self.assertEqual(first_appearances(batches,2), [2,1,0])
        with self.assertRaises(ValueError):
            first_appearances(batches,3)

    def test_margin_evidence_keeps_only_retained_rows_on_history_cursor(self):
        from experiments.loop_correction.archive import check_margins
        from experiments.long_training_retention.catalog import digest
        won = dict(answers=32, covered=30, selected=91, selected_eos=10, margin=3., retained=True)
        missed = dict(answers=32, covered=0, selected=0, selected_eos=0, retained=False)
        records = [dict(calibration=[won], weights="other"),
                   dict(calibration=[missed,won,won,missed], task="X", cal_ids="id", weights="before"),
                   dict(weights="after", b=[1.,.5,.75], recomputed=dict(shared=[1.,.4,.6],depth=[0.,.1,.15]))]
        kept = dict(answers=32,covered=30,selected=91,eos=10,reference=3.,lost=3,lost_eos=1,
                    actual_delta=-.8,fixed_delta=-.3,changed_competitor=20,answers_down=21)
        empty = dict(answers=32,covered=0,selected=0,eos=0,reference=None,lost=0,lost_eos=0,
                     actual_delta=None,fixed_delta=None,changed_competitor=0,answers_down=0)
        groups = [dict(empty,group=1,predicted=None),dict(kept,group=2,predicted=.5),
                  dict(kept,group=3,predicted=.75),dict(empty,group=4,predicted=None)]
        source = dict(signature='sig', method='ours',tag='ouro-crg',n=64000,task='X',origin=2,k=3,
                      original="before", evaluated="after", script="abc", ids="id")
        training = dict(signature='sig', trajectory=records,
                        configuration=dict(method="ours",tag="ouro-crg",budget=64000))
        def check():
            return check_margins(training,dict(source=source, groups=groups,digest=digest(groups)), 2, 3, "abc")
        self.assertEqual(check()[2]['depth'],.15)
        groups[2]['predicted'] = .5
        with self.assertRaises(ValueError):
            check()
        groups[2]['predicted'] = .75
        source['ids'] = "wrong"
        with self.assertRaises(ValueError):
            check()

    def test_native_inkling_and_raw_vllm_identifiers(self):
        from experiments.loop_correction.archive import output_hash
        from experiments.long_training_retention.catalog import digest
        ids = [1,3,4,199999]
        self.assertEqual(output_hash(dict(token_ids=ids)), output_hash(dict(token_ids_sha256=digest(ids))))
        for bad in [{}, dict(token_ids_sha256=""), dict(token_ids_sha256="x"*64)]:
            with self.assertRaises(ValueError):
                output_hash(bad)

    def test_slack_by_parameter_and_cursor(self):
        history = dict(g=torch.tensor([[2.,0.],[0.,1.]]), h=torch.tensor([[1.,-1.],[.5,-.5]]),
                       origin=torch.tensor([2.,2.]))
        c = torch.tensor([.25,-.25])
        before = torch.tensor([0.,0.])
        rows = split_prediction(history, torch.tensor([3.,2.]), c, before, [4.5,.25])
        self.assertEqual(rows['shared'], [4.,0.])
        self.assertEqual(rows['depth'], [.5,.25])
        with self.assertRaises(ValueError):
            split_prediction(history, torch.tensor([3.,2.]), c, before, [4.5,.1])
        with self.assertRaises(ValueError):
            split_prediction(history, torch.tensor([3.,2.]), c, before, [])

    def test_deterministic_archive(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'out.gz'
            save_gz(path, dict(key=[2,1], example=4.4))
            b = path.read_bytes()
            save_gz(path, dict(example=4.4, key=[2,1]))
            self.assertEqual(b,path.read_bytes())
            self.assertEqual(read_gz(path)['key'],[2,1])

    def test_paired_decoder_receipts(self):
        a = dict(projection="a", ids="b", model="c", cap=3, task="t", score=10, prompts="p")
        guard_frames(a, a|dict(score=11))
        for key in ("projection","ids","model","cap","task","prompts"):
            with self.assertRaises(ValueError):
                guard_frames(a, a|{key:"other"})

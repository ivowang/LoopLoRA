import unittest

from experiments.lgr import error_patterns as ep


class TestAnswerDifferences(unittest.TestCase):
    def test_count_changed_entries_after_parsing_not_text_tokens(self):
        self.assertEqual(ep.difference(3,'[[1,2],[2,0]]','1 2\n3 0',True,False),'one')
        self.assertEqual(ep.difference(8,'1 2\n3 0','[[3,2],[4,0]]',True,False),'two')
        self.assertEqual(ep.difference(8,'1 2\n3 0','0 2\n0 1',True,False),'more')
        with self.assertRaises(ValueError):
            ep.difference(8,'1 2\n3 0','[[1,2],[3,0]]',True,False)
        with self.assertRaises(ValueError):
            ep.difference(8,'1 2\n3 0','1 2',True,False)

    def test_impossible_is_a_separate_decision_and_length_is_separate_from_format(self):
        for first,last,expected in [('002','1','one'),('0','3','more'),('0','-1','to_no'),
                                    ('-1','0','from_no')]:
            self.assertEqual(ep.difference(2,first,last,True,False),expected)
        self.assertEqual(ep.difference(2,'7','6',True,True),'capped')
        self.assertEqual(ep.difference(2,'7','bad',False,False),'invalid')
        with self.assertRaises(ValueError):
            ep.difference(2,'04','4',True,False)

    def test_counts_bind_ordered_loss_flags_and_copy_is_an_overlapping_count(self):
        a={'pass':[1,0,1,1,1]}
        b={'pass':[0,0,1,0,0],'valid':[1,1,1,0,1],'length':[0,0,0,0,0],
           'identity_output':[1,1,1,0,0]}
        items=['one','invalid','more']
        counts=ep.counts(3,a,b,items)
        self.assertEqual((counts['lost'],counts['copy'],counts['one'],counts['invalid']),(3,1,1,1))
        for bad in (items[:-1],items[::-1][1:]+['one'],['to_no','invalid','more']):
            with self.assertRaises(ValueError):
                ep.counts(3,a,b,bad)

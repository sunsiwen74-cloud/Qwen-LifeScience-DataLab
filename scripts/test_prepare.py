import unittest
from prepare import normalize, split, duplicates, coverage


class QC(unittest.TestCase):
    def setUp(self):
        self.x = dict(QUESTION='Does X affect Y?', CONTEXTS=['We compared groups.', 'Y increased 10%.'],
                      LABELS=['METHODS','RESULTS'], MESHES=['Y'], LONG_ANSWER='Y increased 15%.',
                      final_decision='yes',reasoning_required_pred='yes')

    def test_screen(self):
        row = normalize('1',self.x)
        self.assertIn('unmatched_conclusion_percentage',row['review'])
        self.assertEqual(coverage(row,row['priority'],2),2)
        self.assertEqual(coverage(row,[0,1],2),0)

    def test_reject(self):
        for change in [dict(LONG_ANSWER=' '),dict(final_decision='unknown'),dict(LABELS=[]),
                       dict(LONG_ANSWER='Y increased 10%.')]:
            with self.assertRaises(ValueError):
                normalize('1',{**self.x,**change})

    def test_duplicate(self):
        r = normalize('1',self.x)
        hits = list(duplicates({'1':r,'2':dict(r,question='Does X affect Y here?')}))
        self.assertEqual([h[3] for h in hits],['near','exact'])

    def test_holdout(self):
        rows = {str(i):{'label':'yes'} for i in range(100)}
        groups = split(rows,{'1'})
        self.assertEqual(groups['1'],'test')
        self.assertEqual(list(groups.values()).count('val'),50)


if __name__=='__main__':
    unittest.main()

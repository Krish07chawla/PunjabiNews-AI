import sys,unittest,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from neural_network import NeuralNetwork,gradient_check,ACTIVATIONS
from optimizers import OPTIMIZERS
from regularization import inverted_dropout_mask,EarlyStopping
from preprocessing import clean_text,normalize
class Mathematics(unittest.TestCase):
 def test_gradients_all_activations_and_outputs(self):
  rng=np.random.default_rng(12);x=rng.normal(size=(5,3))
  for act in ACTIVATIONS:
   for k in [1,3]:
    with self.subTest(act=act,k=k):
     net=NeuralNetwork([3,4,k],activation=act,init='xavier',l1=1e-3,l2=1e-2,seed=3,dtype=np.float64)
     y=np.arange(5)%max(k,2)
     self.assertLess(gradient_check(net,x,y),1e-6)
 def test_optimizers_update(self):
  for name,cls in OPTIMIZERS.items():
   with self.subTest(name=name):
    p=[np.array([1.,-1.])];g=[np.array([2.,-3.])];old=p[0].copy();opt=cls(lr=.01)
    opt.update(p,g);self.assertTrue(np.all((p[0]-old)*g[0]<0));self.assertTrue(np.isfinite(p[0]).all())
    if name=='Batch GD':self.assertEqual(opt.batch_size(10,4),10)
    elif name=='SGD':self.assertEqual(opt.batch_size(10,4),1)
    else:self.assertEqual(opt.batch_size(10,4),4)
 def test_dropout_expectation(self):
  a=inverted_dropout_mask((100000,),.4,np.random.default_rng(42))
  self.assertAlmostEqual(float(a.mean()),1,places=2);self.assertTrue(set(np.unique(a)).issubset({0.,np.float32(1/.6)}))
 def test_early_stopping_restores_snapshot(self):
  e=EarlyStopping(2);p=[np.array([1.])]
  self.assertFalse(e.should_stop(1,.5,p));p[0][0]=9
  self.assertFalse(e.should_stop(2,.6,p));self.assertTrue(e.should_stop(3,.7,p));self.assertEqual(e.best_params[0][0],1)
 def test_preprocessing(self):
  self.assertEqual(normalize('ਫ਼ਿਲਮ'),'ਫਿਲਮ')
  self.assertEqual(clean_text('ਇਹ ਅਤੇ ਹੈ'),'')
  self.assertIn('ਕ੍ਰਿਕਟ',clean_text('ਕ੍ਰਿਕਟ https://example.com'))
class Dataset(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.df=pd.read_csv(ROOT/'dataset/expanded.csv').fillna('')
 def test_unique_and_source(self):
  self.assertEqual(self.df.id.nunique(),len(self.df))
  self.assertEqual(len(self.df),5304);self.assertEqual(self.df.label.nunique(),6)
  self.assertEqual(self.df.source.nunique(),2)
  self.assertFalse(self.df[['head_clean','article_clean']].eq('').all(axis=1).any())
 def test_original_split_preserved(self):
  orig=pd.read_csv(ROOT/'dataset/processed.csv')
  merged=self.df[self.df.source=='AI4Bharat'].merge(orig[['clean_text','split','label']],left_on='article_clean',right_on='clean_text')
  self.assertEqual(len(merged),len(orig));self.assertTrue((merged.split_x==merged.split_y).all());self.assertTrue((merged.label_x==merged.label_y).all())
 def test_split_disjoint(self):
  for col in ['id','head_clean','article_clean']:
   parts=[set(self.df.loc[self.df.split==s,col])-{''} for s in ['train','val','test']]
   if col=='head_clean':
    # Source-level grouping was guaranteed for new records. Original data may have repeated headlines.
    ext=self.df[self.df.source=='L3Cube'];parts=[set(ext.loc[ext.split==s,col])-{''} for s in ['train','val','test']]
   self.assertFalse(parts[0]&parts[1]);self.assertFalse(parts[0]&parts[2]);self.assertFalse(parts[1]&parts[2])
if __name__=='__main__':unittest.main(verbosity=2)

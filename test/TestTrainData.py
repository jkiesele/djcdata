from djcdata.TrainData import TrainData
from djcdata.SimpleArray import SimpleArray
import numpy as np
import unittest
import os
import sys
import tempfile
import shutil
import struct
sys.path.append(os.path.dirname(__file__))
from djctest_helpers import flat_td, ragged_td

class TestTrainData(unittest.TestCase):
    
    def createSimpleArray(self, dtype, length=500, shape=None):
        arr = np.array(np.random.rand(length,3,5,6)*100., dtype=dtype)
        rs = np.array([0,100,230,length],dtype='int64')
        return SimpleArray(arr, rs)
    
    def sub_test_store(self, readWrite):
        td = TrainData()
        x,y,w = self.createSimpleArray('int32'), self.createSimpleArray('float32'), self.createSimpleArray('int32')
        x_orig=x.copy()
        x2,y2,_ = self.createSimpleArray('float32'), self.createSimpleArray('float32'), self.createSimpleArray('int32')
        x2_orig=x2.copy()
        y_orig=y.copy()
        
        td._store([x,x2], [y,y2], [w])
        
        if readWrite:
            td.writeToFile("testfile.tdjctd")
            td = TrainData()
            td.readFromFile("testfile.tdjctd")
            os.system('rm -f testfile.tdjctd')
        
        shapes = td.getNumpyFeatureShapes()
        self.assertEqual([[3, 5, 6], [1], [3, 5, 6], [1]], shapes,"shapes")
        
        self.assertEqual(2, td.nFeatureArrays())
        self.assertEqual(2, td.nTruthArrays())
        self.assertEqual(1, td.nWeightArrays())
        
        f = td.transferFeatureListToNumpy(False)
        t = td.transferTruthListToNumpy(False)
        w = td.transferWeightListToNumpy(False)
        
        xnew = SimpleArray(f[0],np.array(f[1],dtype='int64'))
        self.assertEqual(x_orig, xnew)
        
        xnew = SimpleArray(f[2],np.array(f[3],dtype='int64'))
        self.assertEqual(x2_orig, xnew)
        
        ynew = SimpleArray(t[0],np.array(t[1],dtype='int64'))
        self.assertEqual(y_orig, ynew)
        
    def test_store(self):  
        print('TestTrainData: store')
        self.sub_test_store(False)  
        
    def test_readWrite(self):
        print('TestTrainData: readWrite')
        self.sub_test_store(True) 
        
    def nestedEqual(self,l,l2):
        for a,b in zip(l,l2):
            if not np.all(a==b):
                return False
        return True
    
    def test_AddToFile(self):
        print('TestTrainData: AddToFile')
        
        td = TrainData()
        x,y,w = self.createSimpleArray('int32'), self.createSimpleArray('float32'), self.createSimpleArray('int32')
        xo,yo,wo = x.copy(),y.copy(),w.copy()
        x2,y2,_ = self.createSimpleArray('float32'), self.createSimpleArray('float32'), self.createSimpleArray('int32')
        x2o,y2o = x2.copy(),y2.copy()
        td._store([x,x2], [y,y2], [w])
        
        td.writeToFile("testfile.tdjctd")
        td.addToFile("testfile.tdjctd")
        
        
        td2 = TrainData()
        td2._store([xo,x2o], [yo,y2o], [wo])
        td2.append(td)
        
        td.readFromFile("testfile.tdjctd")
        os.system('rm -f testfile.tdjctd')
        
        
        self.assertEqual(td,td2)
        
    def test_slice(self):
        print('TestTrainData: skim')
        a = self.createSimpleArray('int32',600)
        b = self.createSimpleArray('float32',600)
        d = self.createSimpleArray('float32',600)

        a_slice = a.getSlice(2,3)
        b_slice = b.getSlice(2,3)
        d_slice = d.getSlice(2,3)

        td = TrainData()
        td._store([a,b], [d], [])
        td_slice = td.getSlice(2,3)
        
        fl = td_slice.transferFeatureListToNumpy(False)
        tl = td_slice.transferTruthListToNumpy(False)
        a_tdslice = SimpleArray(fl[0],fl[1])
        b_tdslice = SimpleArray(fl[2],fl[3])
        d_tdslice = SimpleArray(tl[0],tl[1])

        self.assertEqual(a_slice, a_tdslice)
        self.assertEqual(b_slice, b_tdslice)
        self.assertEqual(d_slice, d_tdslice)
        
        #test skim
        td.skim(2)
        fl = td.transferFeatureListToNumpy(False)
        tl = td.transferTruthListToNumpy(False)
        a_tdslice = SimpleArray(fl[0],fl[1])
        b_tdslice = SimpleArray(fl[2],fl[3])
        d_tdslice = SimpleArray(tl[0],tl[1])
        
        self.assertEqual(a_slice, a_tdslice)
        self.assertEqual(b_slice, b_tdslice)
        self.assertEqual(d_slice, d_tdslice)
        
            
        
    def test_split(self):
        print('TestTrainData: split')
        a = self.createSimpleArray('int32')
        b = self.createSimpleArray('float32',600)
        c = self.createSimpleArray('int32')
        d = self.createSimpleArray('float32',400)
        all_orig = [a.copy(),b.copy(),c.copy(),d.copy()]
        all_splitorig = [sa.split(2) for sa in all_orig]
        
        td = TrainData()
        td._store([a,b], [c,d], [])
        
        
        tdb = td.split(2)
        f = tdb.transferFeatureListToNumpy(False)
        t = tdb.transferTruthListToNumpy(False)
        _ = tdb.transferWeightListToNumpy(False)
        all_split = [SimpleArray(f[0],f[1]), SimpleArray(f[2],f[3]),
                     SimpleArray(t[0],t[1]), SimpleArray(t[2],t[3])]
        
        self.assertEqual(all_splitorig,all_split)
        
    def test_KerasDTypes(self):
        print('TestTrainData: split')
        a = self.createSimpleArray('int32')
        b = self.createSimpleArray('float32',600)
        c = self.createSimpleArray('int32')
        d = self.createSimpleArray('float32',400)
        
        td = TrainData()
        td._store([a,b], [c,d], [])
        
        #data, rs, data, rs
        self.assertEqual(td.getNumpyFeatureDTypes(), ['int32','int64','float32','int64'])
        

    def test_emptyRoundTrip_flat(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, 'empty.djctd')
        td = flat_td([])
        td.writeToFile(path)
        td2 = TrainData()
        td2.readFromFile(path)
        self.assertTrue(td2 == td)
        self.assertEqual(td2.nElements(), 0)
        self.assertEqual(td2.nFeatureArrays(), 1)
        self.assertEqual(td2.getNumpyFeatureShapes(), [[2]])
        self.assertEqual(td2.getNumpyFeatureDTypes(), ['float32'])
        f = td2.transferFeatureListToNumpy(False)
        self.assertEqual(len(f), 1)
        self.assertEqual(f[0].shape, (0, 2))
        shutil.rmtree(d, ignore_errors=True)

    def test_emptyLegacyEncoding(self):
        d = tempfile.mkdtemp()
        new_path = os.path.join(d, 'new.djctd')
        legacy_path = os.path.join(d, 'legacy.djctd')
        td = flat_td([])
        td.writeToFile(new_path)
        with open(new_path, 'rb') as fd:
            data = fd.read()
        pattern = struct.pack('<f', 2.1) + b'\x00' * 9
        legacy = struct.pack('<f', 2.1) + b'\x01' + b'\x00' * 8
        self.assertEqual(data.count(pattern), 2)
        with open(legacy_path, 'wb') as fd:
            fd.write(data.replace(pattern, legacy))
        td2 = TrainData()
        td2.readFromFile(legacy_path)
        self.assertTrue(td2 == td)
        shutil.rmtree(d, ignore_errors=True)

    def test_emptyRoundTrip_ragged(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, 'empty.djctd')
        td = ragged_td([], [])
        td.writeToFile(path)
        td2 = TrainData()
        td2.readFromFile(path)
        self.assertTrue(td2 == td)
        self.assertEqual(td2.nElements(), 0)
        self.assertEqual(td2.getNumpyFeatureShapes(), [[2], [1]])
        self.assertEqual(td2.getNumpyFeatureDTypes(), ['float32', 'int64'])
        self.assertEqual(td2.getTruthRaggedFlags(), [True])
        f = td2.transferFeatureListToNumpy(False)
        self.assertEqual(len(f), 2)
        self.assertEqual(f[0].shape, (0, 2))
        self.assertEqual(f[1].shape, (1, 1))
        self.assertEqual(f[1][0, 0], 0)
        shutil.rmtree(d, ignore_errors=True)

    def test_writeToUnwritablePath(self):
        d = tempfile.mkdtemp()
        missing = os.path.join(d, 'no_such_dir', 'x.djctd')
        with self.assertRaises(RuntimeError):
            flat_td([0]).writeToFile(missing)
        with self.assertRaises(RuntimeError):
            flat_td([0]).addToFile(missing)
        shutil.rmtree(d, ignore_errors=True)

    def test_readIn(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, 'f.djctd')
        td = flat_td([0,1,2])
        td.writeToFile(path)
        a = TrainData()
        a.readIn(path)
        self.assertTrue(a == td)
        b = TrainData()
        b.readIn(path, True)
        self.assertEqual(b.nElements(), 3)
        self.assertEqual(b.getNumpyFeatureShapes(), [[2]])
        shutil.rmtree(d, ignore_errors=True)

    def test_appendedBlocksMetaData(self):
        outdir = tempfile.mkdtemp()
        path = os.path.join(outdir, 'file_0.djctd')
        ragged_td([0,1,2], [2,3,1]).writeToFile(path)
        ragged_td([10,11,12,13], [1,2,2,3]).addToFile(path)
        m = TrainData()
        m.readMetaDataFromFile(path)
        self.assertEqual(m.nElements(), 7)
        full = TrainData()
        full.readFromFile(path)
        self.assertEqual(full.nElements(), 7)
        shutil.rmtree(outdir, ignore_errors=True)

import numpy as np
from djcdata import TrainData, DataCollection, SimpleArray
import shutil
import unittest
import os
import sys
sys.path.append(os.path.dirname(__file__))
from djctest_helpers import flat_td, ragged_td, write_collection, epoch_event_ids

class RaggedTester(object):
    def __init__(self, max_per_rs=543):
        self.max_per_rs=max_per_rs

    def createEvent(self,length: int,dtype='float32'):
        a = np.arange(length,dtype=dtype)
        a = np.expand_dims(a,axis=1)
        return a
    
    def checkEvent(self,a,dtype='float32'):
        checkarr = self.createEvent(len(a),dtype)
        return np.all(checkarr==a) and checkarr.dtype == a.dtype
        
    
    
    def createData(self,ntotal):
        segments = np.random.randint(2,self.max_per_rs,size=ntotal) #8347
        row_splits = [0]
        data=[]
        for s in segments:
            data.append(self.createEvent(s))
            row_splits.append(s+row_splits[-1])
        
        return np.concatenate(data), np.array(row_splits,dtype='int64')

    def checkData(self,data,rs,dtype='float32'):
        rs = rs[:,0]#djc format
        for i in range(len(rs)-1):
            ea=data[rs[i]:rs[i+1]]
            if not self.checkEvent(ea,dtype):
                return False
        return True
 
import tempfile 
class TempFileList(object):
    def __init__(self, length=1):
        self._files=[tempfile.NamedTemporaryFile(delete=True) for _ in range(length)]
        self.filenames = [f.name for f in self._files]
        
    def __del__(self):
        for f in self._files:
            f.close()
    
        
            
class TempDir(object):
    def __init__(self, delete=True):
        self.path = tempfile.mkdtemp()
        self.delete=delete
        print(self.path)
        
    def __del__(self):
        if not self.delete:
            return
        shutil.rmtree(self.path)
        
class TempDirName(object):
    def __init__(self):
        td=TempDir(delete=True)
        self.path=td.path
        del td
    
          

## self-consistency check

raggedtester=RaggedTester()

class TrainData_test(TrainData):
    def __init__(self,nsamples=[12,101]):
        super(TrainData_test,self).__init__()
        self.nsamples = nsamples
    
    def convertFromSourceFile(self, filename, weighterobjects, istraining):
        global raggedtester
        import hashlib     
        
        print('creating...',filename) 
        
        seed = int(hashlib.sha1(filename.encode('utf-8')).hexdigest(), 16) % (10 ** 8)
        np.random.seed(seed)
        nsamples = np.random.randint(self.nsamples[0],self.nsamples[1],size=1)
        data,rs = raggedtester.createData(nsamples)
        
        farr = SimpleArray(data, rs,name="features_ragged")
        true_arr = SimpleArray(data, rs,name="truth_ragged")
        farrint = SimpleArray(np.array(data,dtype='int32'), rs, name="features_int_ragged")
        #farr.createFromNumpy()
        
        return [farr,farrint],[true_arr],[]
    


class TrainData_marker(TrainData):
    def __init__(self):
        super(TrainData_marker,self).__init__()

    def marker(self):
        return 42


class TestTrainDataGenerator(unittest.TestCase):
        
    def test_fullGenerator(self):
        print("TestTrainDataGenerator full generator")
        
        passed = True
        
        n_files=11
        n_per_batch=2078
        files = TempFileList(n_files)
        dcoutdir = TempDirName()
    
        n_per_batch=n_per_batch
        
        dc = DataCollection()
        dc.dataclass = TrainData_test
        dc.sourceList = [f for f in files.filenames]
        dc.no_copy_on_convert=True #no shm write
        #dc.batch_mode=True
        dc.createDataFromSource(TrainData_test, outputDir=dcoutdir.path)
        
        gen = dc.invokeGenerator()
        gen.setBatchSize(n_per_batch)
        
        for epoch in range(10):
            gen.prepareNextEpoch()
            for b in range(gen.getNBatches()):
                d,t = next(gen.feedNumpyData())
                data,rs, dint, _ = d[0],d[1],d[2],d[3]
                truth = t[0]
                
                datagood = raggedtester.checkData(data, rs)
                datagood = datagood and raggedtester.checkData(dint, rs, 'int32')
                datagood = datagood and raggedtester.checkData(truth, rs)
                
                if not datagood:
                    print('epoch',epoch, 'batch',b,'broken')
                    passed=False
                    break
                if rs[-1,0] > n_per_batch:
                    print('maximum batch size exceeded for batch ',b, 'epoch', epoch)
                    passed = False
                    break
                
            gen.shuffleFileList()
            
        shutil.rmtree(dcoutdir.path)
        self.assertTrue(passed)
        
    def test_fullGeneratorDict(self):
        print("TestTrainDataGenerator full generator with dictionary")
        
        passed = True
        
        n_files=11
        n_per_batch=2078
        files = TempFileList(n_files)
        dcoutdir = TempDirName()
    
        n_per_batch=n_per_batch
        
        dc = DataCollection()
        dc.dataclass = TrainData_test
        dc.sourceList = [f for f in files.filenames]
        dc.no_copy_on_convert=True
        dc.createDataFromSource(TrainData_test, outputDir=dcoutdir.path)
        
        gen = dc.invokeGenerator()
        gen.setBatchSize(n_per_batch)
        gen.dict_output = True
        
        for epoch in range(10):
            gen.prepareNextEpoch()
            for b in range(gen.getNBatches()):
                d,t = next(gen.feedNumpyData())
                data,rs, dint = d['features_ragged'],d['features_ragged_rowsplits'],d['features_int_ragged']
                truth = t['truth_ragged']
                
                datagood = raggedtester.checkData(data, rs)
                datagood = datagood and raggedtester.checkData(dint, rs, 'int32')
                datagood = datagood and raggedtester.checkData(truth, rs)
                
                if not datagood:
                    print('epoch',epoch, 'batch',b,'broken')
                    passed=False
                    break
                if rs[-1] > n_per_batch:
                    print('maximum batch size exceeded for batch ',b, 'epoch', epoch)
                    passed = False
                    break
                
            gen.shuffleFileList()
            
        shutil.rmtree(dcoutdir.path)
        self.assertTrue(passed)

    def test_missingFileRaises(self):
        dc, dcpath, outdir = write_collection([flat_td(range(0,5)), flat_td(range(10,15)), flat_td(range(20,25))])
        dc.setBatchSize(4)
        gen = dc.invokeGenerator()
        gen.setFileTimeout(1)
        os.remove(dc.getSamplePath(dc.samples[0]))
        gen.prepareNextEpoch()
        with self.assertRaises(RuntimeError):
            gen.getBatch()
        gen.clear()
        shutil.rmtree(outdir, ignore_errors=True)

    def test_emptyFile_flat(self):
        A = list(range(0,5))
        B = list(range(10,17))
        E = []
        for order in [[A, E, B], [E, A, B], [A, B, E]]:
            with self.subTest(order=order):
                dc, dcpath, outdir = write_collection([flat_td(ids) for ids in order])
                dc.setBatchSize(4)
                gen = dc.invokeGenerator()
                self.assertEqual(gen.getNTotal(), 12)
                self.assertEqual(epoch_event_ids(gen, ragged=False), [[0,1,2,3],[4,10,11,12],[13,14,15,16]])
                self.assertEqual(epoch_event_ids(gen, ragged=False), [[0,1,2,3],[4,10,11,12],[13,14,15,16]])
                shutil.rmtree(outdir, ignore_errors=True)

    def test_emptyFile_ragged(self):
        A = ([0,1,2], [2,3,1])
        B = ([10,11,12,13], [1,2,2,3])
        E = ([], [])
        for order in [[A, E, B], [E, A, B], [A, B, E]]:
            with self.subTest(order=order):
                dc, dcpath, outdir = write_collection([ragged_td(ids, counts) for ids, counts in order])
                dc.setBatchSize(5)
                gen = dc.invokeGenerator()
                self.assertEqual(gen.getNTotal(), 7)
                self.assertEqual(epoch_event_ids(gen, ragged=True), [[0,1],[2,10,11],[12,13]])
                self.assertEqual(epoch_event_ids(gen, ragged=True), [[0,1],[2,10,11],[12,13]])
                shutil.rmtree(outdir, ignore_errors=True)

    def test_sumOfSquaresBatching(self):
        with self.subTest(case='squared_skip'):
            dc, dcpath, outdir = write_collection([ragged_td(list(range(10)), [3,4,5,2,2,6,1,1,1,7])])
            dc.batch_uses_sum_of_squares = True
            dc.setBatchSize(30)
            gen = dc.invokeGenerator()
            self.assertEqual(gen.getNBatches(), 4)
            self.assertEqual(epoch_event_ids(gen, ragged=True), [[0,1],[2,3],[4],[6,7,8]])
            shutil.rmtree(outdir, ignore_errors=True)
        with self.subTest(case='squared_keep'):
            dc, dcpath, outdir = write_collection([ragged_td(list(range(10)), [3,4,5,2,2,6,1,1,1,7])])
            dc.batch_uses_sum_of_squares = True
            dc.setBatchSize(30)
            gen = dc.invokeGenerator()
            gen.setSkipTooLargeBatches(False)
            self.assertEqual(gen.getNBatches(), 6)
            self.assertEqual(epoch_event_ids(gen, ragged=True), [[0,1],[2,3],[4],[5],[6,7,8],[9]])
            shutil.rmtree(outdir, ignore_errors=True)
        with self.subTest(case='plain'):
            dc, dcpath, outdir = write_collection([ragged_td(list(range(10)), [3,4,5,2,2,6,1,1,1,7])])
            dc.batch_uses_sum_of_squares = False
            dc.setBatchSize(9)
            gen = dc.invokeGenerator()
            self.assertEqual(gen.getNBatches(), 4)
            self.assertEqual(epoch_event_ids(gen, ragged=True), [[0,1],[2,3,4],[5,6,7,8],[9]])
            shutil.rmtree(outdir, ignore_errors=True)

    def test_invokeGeneratorFromDataCollection(self):
        dc, dcpath, outdir = write_collection([flat_td(range(0,5)), flat_td(range(10,17))])
        from djcdata.dataPipeline import invokeGeneratorFromDataCollection
        gen = invokeGeneratorFromDataCollection(dcpath, 4)
        self.assertEqual(gen.getNTotal(), 12)
        self.assertEqual(gen.getBatchSize(), 4)
        self.assertEqual(gen.getNBatches(), 3)
        shutil.rmtree(outdir, ignore_errors=True)

    def test_feedTrainDataCast(self):
        dc, dcpath, outdir = write_collection([flat_td(range(0,5)), flat_td(range(10,17))])
        dc.dataclass = TrainData_marker
        dc.setBatchSize(4)
        gen = dc.invokeGenerator()
        gen.prepareNextEpoch()
        tds = list(gen.feedTrainData())
        self.assertEqual(len(tds), 3)
        for td in tds:
            self.assertTrue(isinstance(td, TrainData_marker))
            self.assertEqual(td.marker(), 42)
        self.assertEqual(sum(td.nElements() for td in tds), 12)
        shutil.rmtree(outdir, ignore_errors=True)

    def test_appendedBlocks(self):
        outdir = tempfile.mkdtemp()
        path = os.path.join(outdir, 'file_0.djctd')
        ragged_td([0,1,2], [2,3,1]).writeToFile(path)
        ragged_td([10,11,12,13], [1,2,2,3]).addToFile(path)
        dc = DataCollection()
        dc.samples = ['file_0.djctd']
        dc.dataDir = outdir + '/'
        dc.setBatchSize(5)
        gen = dc.invokeGenerator()
        self.assertEqual(gen.getNTotal(), 7)
        self.assertEqual(epoch_event_ids(gen, ragged=True), [[0,1],[2,10,11],[12,13]])
        shutil.rmtree(outdir, ignore_errors=True)

if __name__ == "__main__":
    unittest.main()
import numpy as np
from djcdata import TrainData, DataCollection
import shutil
import unittest
import os
import sys
import subprocess
import tempfile
import pickle

sys.path.append(os.path.dirname(__file__))
from TestTrainDataGenerator import TempFileList, TempDirName
from djctest_helpers import flat_td, write_collection


class TrainData_weightertest(TrainData):
    '''
    The weighter object stores the number of source files it was created from.
    Every converted feature entry is filled with that number, so the output
    files show which weighter objects were used during the conversion.
    '''
    def __init__(self):
        super(TrainData_weightertest,self).__init__()

    def createWeighterObjects(self, allsourcefiles):
        return {'n_sources': len(allsourcefiles)}

    def convertFromSourceFile(self, filename, weighterobjects, istraining):
        feat = np.full((10,1), weighterobjects['n_sources'], dtype='float32')
        truth = np.zeros((10,1), dtype='float32')
        return [feat],[truth],[]


class TrainData_crashtest(TrainData):
    '''ends its own process without reporting if the source file contains the word crash'''
    def __init__(self):
        super(TrainData_crashtest,self).__init__()

    def convertFromSourceFile(self, filename, weighterobjects, istraining):
        with open(filename) as f:
            content = f.read()
        if 'crash' in content:
            os._exit(1)
        feat = np.zeros((10,1), dtype='float32')
        truth = np.zeros((10,1), dtype='float32')
        return [feat],[truth],[]


class TestDataCollection(unittest.TestCase):

    def writeFileList(self, files, path):
        with open(path,'w') as f:
            for fn in files.filenames:
                f.write(fn+'\n')

    def convert(self, files, outdir, takeweightersfrom='', istestdata=False):
        listdir = TempDirName()
        os.mkdir(listdir.path)
        filelist = listdir.path+'/filelist.txt'
        self.writeFileList(files, filelist)

        dc = DataCollection()
        dc.no_copy_on_convert=True #no shm write
        dc.istestdata=istestdata
        dc.convertListOfSourceFiles(filelist, TrainData_weightertest, outdir,
                                    takeweightersfrom=takeweightersfrom)
        shutil.rmtree(listdir.path)
        return outdir+'/dataCollection.djcdc'

    def checkConverted(self, dcfile, n_sources_expected):
        dc = DataCollection(dcfile)
        self.assertEqual({'n_sources': n_sources_expected}, dc.weighterobjects)
        self.assertTrue(len(dc.samples) > 0)
        for s in dc.samples:
            td = TrainData()
            td.readFromFile(dc.getSamplePath(s))
            f = td.transferFeatureListToNumpy(False)
            self.assertTrue(np.all(f[0] == n_sources_expected), s)

    def test_useWeightersFrom(self):
        print('TestDataCollection: use weighters from')

        trainfiles = TempFileList(3)
        testfiles = TempFileList(2)
        trainoutdir = TempDirName()
        testoutdir = TempDirName()

        traindc = self.convert(trainfiles, trainoutdir.path)
        self.checkConverted(traindc, 3)

        #weighters must be taken from the training conversion, not recreated from the 2 test files
        testdc = self.convert(testfiles, testoutdir.path,
                              takeweightersfrom=traindc, istestdata=True)
        self.checkConverted(testdc, 3)

        shutil.rmtree(trainoutdir.path)
        shutil.rmtree(testoutdir.path)

    def test_newWeighters(self):
        print('TestDataCollection: new weighters')

        files = TempFileList(2)
        outdir = TempDirName()

        dcfile = self.convert(files, outdir.path)
        self.checkConverted(dcfile, 2)

        shutil.rmtree(outdir.path)

    def test_deadChildDoesNotHang(self):
        import signal, tempfile
        srcdir = tempfile.mkdtemp()
        outdir = TempDirName()
        sources = []
        for name, content in [('a.src','ok'), ('b.src','crash'), ('c.src','ok')]:
            p = os.path.join(srcdir, name)
            with open(p, 'w') as f:
                f.write(content)
            sources.append(p)

        dc = DataCollection()
        dc.sourceList = sources
        dc.no_copy_on_convert = True
        dc.nprocs = 2   # must not be 1: the conversion has to run in child processes

        def on_timeout(signum, frame):
            raise TimeoutError('conversion did not return')
        old = signal.signal(signal.SIGALRM, on_timeout)
        signal.alarm(120)
        try:
            with self.assertRaisesRegex(Exception, 'write not successful'):
                dc.createDataFromSource(TrainData_crashtest, outputDir=outdir.path)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
            shutil.rmtree(srcdir, ignore_errors=True)
            shutil.rmtree(outdir.path, ignore_errors=True)

    def test_splitKeepsSourceList(self):
        dc = DataCollection()
        dc.samples = ['a','b','c','d','e']
        dc.sourceList = ['A','B','C','D','E']
        out = dc.split(0.8)
        self.assertEqual(dc.samples, ['a','b','c','d'])
        self.assertEqual(dc.sourceList, ['A','B','C','D'])
        self.assertEqual(out.samples, ['e'])
        self.assertEqual(out.sourceList, ['E'])
        dc2 = DataCollection()
        dc2.samples = ['a','b','c','d','e']
        dc2.sourceList = ['A']
        out2 = dc2.split(0.8)
        self.assertEqual(dc2.sourceList, [])
        self.assertEqual(out2.sourceList, [])

    def test_nprocsArgument(self):
        self.assertEqual(DataCollection().nprocs, -1)
        self.assertEqual(DataCollection(nprocs=1).nprocs, 1)

    def test_validate(self):
        tds = [flat_td(range(0,3)), flat_td(range(10,13)), flat_td(range(20,23))]
        dc, dcpath, outdir = write_collection(tds)
        with open(dc.getSamplePath(dc.samples[1]), 'wb') as fd:
            fd.write(b'\x00' * 64)
        dc.validate()
        self.assertEqual(dc.samples, ['file_0.djctd','file_2.djctd'])
        self.assertEqual(dc.sourceList, ['source_0.root','source_2.root'])
        shutil.rmtree(outdir, ignore_errors=True)

    def test_validateSkipFirst(self):
        tds = [flat_td(range(0,3)), flat_td(range(10,13)), flat_td(range(20,23))]
        dc, dcpath, outdir = write_collection(tds)
        with open(dc.getSamplePath(dc.samples[0]), 'wb') as fd:
            fd.write(b'\x00' * 64)
        dc.validate(skip_first=1)
        self.assertEqual(dc.samples, ['file_0.djctd','file_1.djctd','file_2.djctd'])
        self.assertEqual(dc.sourceList, ['source_0.root','source_1.root','source_2.root'])
        shutil.rmtree(outdir, ignore_errors=True)

    def test_removeEntryScript(self):
        tds = [flat_td(range(0,3)), flat_td(range(10,13)), flat_td(range(20,23))]
        dc, dcpath, outdir = write_collection(tds)
        script = os.path.join(os.path.dirname(__file__), '..', 'src', 'djcdata', 'bin', 'validateDJCDataCollection.py')
        r = subprocess.run([sys.executable, script, dcpath, '--remove', 'file_1.djctd'])
        self.assertEqual(r.returncode, 0)
        dc2 = DataCollection(dcpath)
        self.assertEqual(dc2.samples, ['file_0.djctd','file_2.djctd'])
        self.assertEqual(dc2.sourceList, ['source_0.root','source_2.root'])
        self.assertTrue(os.path.isfile(dcpath + '.backup'))
        shutil.rmtree(outdir, ignore_errors=True)

    def test_removeEntryWithoutSources(self):
        tds = [flat_td(range(0,3)), flat_td(range(10,13)), flat_td(range(20,23))]
        dc, dcpath, outdir = write_collection(tds, with_sources=False)
        dc.removeEntry('file_1.djctd')
        self.assertEqual(dc.samples, ['file_0.djctd','file_2.djctd'])
        self.assertEqual(dc.sourceList, [])
        shutil.rmtree(outdir, ignore_errors=True)

    def test_inRangeOption(self):
        work = tempfile.mkdtemp()
        with open(os.path.join(work, 'datastructures.py'), 'w') as f:
            f.write(
'''import numpy as np
from djcdata import TrainData, SimpleArray

class TrainData_inrange(TrainData):
    def __init__(self):
        super(TrainData_inrange,self).__init__()

    def convertFromSourceFile(self, filename, weighterobjects, istraining):
        f = np.zeros((3,2), dtype='float32')
        t = np.zeros((3,1), dtype='float32')
        return [SimpleArray(f, name='f')], [SimpleArray(t, name='t')], []
''')
        for name in ['a.src', 'b.src', 'c.src', 'd.src']:
            open(os.path.join(work, name), 'w').close()
        with open(os.path.join(work, 'list.txt'), 'w') as f:
            f.write('a.src\nb.src\nc.src\nd.src\n')
        script = os.path.join(os.path.dirname(__file__), '..', 'src', 'djcdata', 'bin', 'convertDJCFromSource.py')
        env = dict(os.environ)
        env['PYTHONPATH'] = work
        r = subprocess.run([sys.executable, script, '-i', 'list.txt', '-o', 'out', '-c', 'TrainData_inrange', '--inRange', '1', '3', '--noramcopy', '--nothreads'], cwd=work, env=env)
        self.assertEqual(r.returncode, 0)
        with open(os.path.join(work, 'out', 'dataCollection.djcdc'), 'rb') as fd:
            samples = pickle.load(fd)
        self.assertEqual(samples, ['b.djctd', 'c.djctd'])
        shutil.rmtree(work, ignore_errors=True)

    def test_conversionExitCode(self):
        work = tempfile.mkdtemp()
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        r = subprocess.run([sys.executable, '-c', 'import djcdata.conversion'], cwd=work, env=env, capture_output=True)
        self.assertEqual(r.returncode, 1)
        self.assertTrue(b'datastructure modules not found' in r.stdout)
        shutil.rmtree(work, ignore_errors=True)

if __name__ == '__main__':
    unittest.main()

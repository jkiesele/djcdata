'''
Shared helpers for tests that need small, fully deterministic data sets.
'''
import os
import tempfile
import numpy as np
from djcdata import TrainData, SimpleArray, DataCollection


def flat_td(ids):
    '''
    Non-ragged TrainData with len(ids) events.
    feature array "f": float32, shape (n,2); column 0 holds the event id, column 1 is zero
    truth array "t":   float32, shape (n,1); zeros
    '''
    ids = np.asarray(ids, dtype='float32')
    f = np.zeros((len(ids), 2), dtype='float32')
    f[:, 0] = ids
    t = np.zeros((len(ids), 1), dtype='float32')
    td = TrainData()
    td._store([SimpleArray(f, name='f')], [SimpleArray(t, name='t')], [])
    return td


def ragged_td(ids, counts):
    '''
    Ragged TrainData with len(ids) events. Event k has counts[k] elements (counts[k] >= 1).
    feature array "f": float32, shape (sum(counts),2); every element row of event k is [ids[k], 0]
    truth array "t":   float32, shape (sum(counts),1); zeros
    Both arrays use the same row splits.
    '''
    ids = np.asarray(ids, dtype='float32')
    counts = np.asarray(counts, dtype='int64')
    assert len(ids) == len(counts)
    rs = np.concatenate([np.zeros(1, dtype='int64'), np.cumsum(counts, dtype='int64')])
    f = np.zeros((int(rs[-1]), 2), dtype='float32')
    f[:, 0] = np.repeat(ids, counts)
    t = np.zeros((int(rs[-1]), 1), dtype='float32')
    td = TrainData()
    td._store([SimpleArray(f, rs, name='f')], [SimpleArray(t, rs, name='t')], [])
    return td


def write_collection(tds, with_sources=True):
    '''
    Writes every TrainData in tds to its own file in a new temporary directory.
    Sample k is named file_<k>.djctd. With with_sources=True its source is source_<k>.root.
    The data class of the collection is the default djcdata TrainData.
    Returns (dc, dcpath, outdir): the DataCollection object, the path of its .djcdc file,
    and the directory. The caller removes outdir.
    '''
    outdir = tempfile.mkdtemp()
    dc = DataCollection()
    for k, td in enumerate(tds):
        name = 'file_%d.djctd' % k
        td.writeToFile(os.path.join(outdir, name))
        dc.samples.append(name)
        if with_sources:
            dc.sourceList.append('source_%d.root' % k)
    dc.dataDir = outdir + '/'
    dcpath = os.path.join(outdir, 'dc.djcdc')
    dc.writeToFile(dcpath)
    return dc, dcpath, outdir


def epoch_event_ids(gen, ragged):
    '''
    Calls gen.prepareNextEpoch(), runs one epoch with gen.feedNumpyData() and returns one list
    of integer event ids per batch, in the order delivered.
    Requires data made with flat_td / ragged_td and a generator with dict_output=False and
    pad_rowsplits=False (the defaults).
    '''
    gen.prepareNextEpoch()
    out = []
    for batch in gen.feedNumpyData():
        x = batch[0]
        if ragged:
            data, rs = x[0], x[1].reshape(-1)
            ids = []
            for i in range(len(rs) - 1):
                seg = data[rs[i]:rs[i + 1], 0]
                assert len(seg) > 0 and np.all(seg == seg[0])
                ids.append(int(seg[0]))
            out.append(ids)
        else:
            out.append([int(v) for v in x[0][:, 0]])
    return out

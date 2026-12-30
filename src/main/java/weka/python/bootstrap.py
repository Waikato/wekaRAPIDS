# Run once in the embedded interpreter, before any learner script. The scripts
# share this file's global namespace.
import ctypes
import os
import sys

if os.path.isdir(os.path.join(sys.prefix, 'conda-meta')):
    # CuPy finds the CUDA headers through CONDA_PREFIX. WEKA may not have been
    # started from an activated environment, or from a different one.
    os.environ['CONDA_PREFIX'] = sys.prefix

# The conda packages of RAPIDS rely on the library path (RPATH) of conda's
# python executable to find these. We run inside java, so load them up front.
for _lib in ('libgcc_s.so.1', 'libstdc++.so.6', 'librapids_logger.so',
             'librmm.so', 'libcudf.so', 'libraft.so', 'libtreelite.so',
             'libnvforest.so', 'libcuml.so', 'libucp.so.0', 'libucxx.so',
             'libucxx_python.so', 'libnccl.so.2'):
    _lib = os.path.join(sys.prefix, 'lib', _lib)
    if os.path.exists(_lib):
        ctypes.CDLL(_lib)

import cudf
import cupy

X = Y = preds = None
dask_client = dask_cluster = None
_columns, _class = {}, None


def begin_data():
    global _columns, _class
    _columns, _class = {}, None


def add_column(values, is_class):
    global _class
    column = cudf.Series(cupy.asarray(values))
    if is_class:
        _class = column
    else:
        _columns[str(len(_columns))] = column


def end_data():
    data = cudf.DataFrame(_columns), _class
    begin_data()
    return data


def to_matrix(values):
    """Turn predictions of any kind into a two-dimensional numpy array."""
    if hasattr(values, 'compute'):
        values = values.compute()
    values = cupy.asnumpy(getattr(values, 'values', values))
    return values.reshape(len(values), -1).astype('float64', order='C')


def start_dask():
    """Start the Dask cluster on first use."""
    global dask_client, dask_cluster
    if dask_client is None:
        from dask.distributed import Client
        from dask_cuda import LocalCUDACluster
        dask_cluster = LocalCUDACluster()
        dask_client = Client(dask_cluster)


def stop_dask():
    global dask_client, dask_cluster
    if dask_client is not None:
        dask_client.close()
        dask_cluster.close()
        dask_client = dask_cluster = None

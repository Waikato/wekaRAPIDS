# Run by JepRuntime with the user's python executable, before Python is
# embedded. Prints Java properties.
import importlib.metadata
import importlib.util
import os
import sys


def show(key, value):
    print(key + '=' + str(value).replace('\\', '\\\\'))


missing = [m for m in ('jep', 'numpy', 'cupy', 'cudf', 'cuml')
           if importlib.util.find_spec(m) is None]
if sys.version_info < (3, 10):
    missing.insert(0, 'Python 3.10 or later')
show('missing', ', '.join(missing))
show('prefix', sys.prefix)
show('executable', sys.executable)
show('python_version', '%d.%d' % sys.version_info[:2])
if 'cuml' not in missing:
    show('cuml_version', importlib.metadata.version('cuml'))
if 'jep' not in missing:
    show('jep_version', importlib.metadata.version('jep'))
    show('jep_library', os.path.join(
        os.path.dirname(importlib.util.find_spec('jep').origin), 'libjep.so'))

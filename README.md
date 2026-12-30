# wekaRAPIDS
wekaRAPIDS is a package that integrates the Nvidia RAPIDS library into the WEKA framework. This way, wekaRAPIDS provides cutting-edge GPU-accelerated algorithms with the easy of use of the WEKA GUI. wekaRAPIDS is also written in Java and easily extensible to include new algorithms from the RAPIDS library.

wekaRAPIDS is part of [Accelerated WEKA](https://waikato.github.io/acceleratedWEKA/). That website still describes version 0.1 of this package; for version 0.2, follow this README.

## Requirements
* Linux and an NVIDIA GPU
* Java 8 or later
* A conda environment with RAPIDS and Jep 4.4.0. Tested with Python 3.12, RAPIDS 26.12 and CUDA 12:

```bash
conda create -n wekarapids --override-channels -c rapidsai -c conda-forge \
    "cuml=26.12.*" "cudf=26.12.*" "dask-cudf=26.12.*" "dask-cuda=26.12.*" "raft-dask=26.12.*" \
    python=3.12 "cuda-version>=12,<13" jep=4.4.0
```

Python 3.8 and 3.9 are only supported by version 0.1 of this package.

## Usage
wekaRAPIDS finds the Python environment by itself, also when WEKA is started from a desktop icon: it uses the `python` in the `PATH` if that has RAPIDS and Jep, and otherwise the newest conda environment that has them.

To choose one yourself, open *Tools > wekaRAPIDS* in the WEKA GUI Chooser. The tab *Python environment* lists your environments and what is missing in them, and you can add others, such as ones not made with conda. The choice applies to all algorithms and later sessions, also on the command line. It is saved in `~/wekafiles/props/wekaRAPIDS.props`.

In a terminal, this command does the same and saves the choice in the same place. Without an environment, it lists those that can be used and asks for one:

```bash
java -cp weka.jar weka.Run SetPythonEnvironment                    # list and choose
java -cp weka.jar weka.Run SetPythonEnvironment my-env             # name of a conda environment
java -cp weka.jar weka.Run SetPythonEnvironment /path/to/env       # or its folder or python
java -cp weka.jar weka.Run SetPythonEnvironment auto               # find one automatically again
```

With Java 16 or later, WEKA 3.8.6 prints `InaccessibleObjectException` errors whenever it starts, also without this package. They don't stop this command. To avoid them, add an option to `java`:

```bash
java --add-opens=java.base/java.lang=ALL-UNNAMED -cp weka.jar weka.Run SetPythonEnvironment
```

To use another environment for a single run, set the environment variable `WEKARAPIDS_PYTHON` to its `bin/python`. It comes before the saved choice:

```bash
WEKARAPIDS_PYTHON=/path/to/env/bin/python java -cp weka.jar weka.Run weka.classifiers.rapids.CuMLRidge -t data.arff
```

Python runs inside the WEKA process, so:
* One WEKA process can use one Python environment. Restart WEKA to use another.
* Training and prediction in Python run one at a time. Stopping a run in the Explorer doesn't interrupt Python; the next run waits for it.
* A crash in native RAPIDS or CUDA code also ends WEKA, so save your work before long runs. Ordinary Python errors, including running out of GPU memory, are reported as usual.
* Models live in GPU memory and are not part of saved WEKA models. A loaded model has to be trained again.

## Algorithms
Each cuML algorithm is a classifier of its own under `weka.classifiers.rapids`, named `CuML` plus its name in cuML. Its settings have the same names and defaults as in [cuML's documentation](https://docs.rapids.ai/api/cuml/stable/), both in the Explorer and on the command line:

```bash
java -cp weka.jar weka.Run weka.classifiers.rapids.CuMLRandomForestClassifier -t data.arff -n_estimators 200 -max_depth 12
```

| | Classification | Regression |
|---|---|---|
| Linear models | `CuMLLogisticRegression`\* `CuMLMBSGDClassifier` | `CuMLLinearRegression`\* `CuMLRidge`\* `CuMLLasso`\* `CuMLElasticNet`\* `CuMLLars` `CuMLMBSGDRegressor` |
| Random forests | `CuMLRandomForestClassifier`\* | `CuMLRandomForestRegressor`\* |
| Nearest neighbours | `CuMLKNeighborsClassifier`\* | `CuMLKNeighborsRegressor`\* |
| Kernels and support vector machines | `CuMLSVC` `CuMLLinearSVC` | `CuMLSVR` `CuMLLinearSVR` `CuMLKernelRidge` |
| Naive Bayes | `CuMLMultinomialNB`\* `CuMLComplementNB` `CuMLBernoulliNB` `CuMLGaussianNB` | |

\* can use several GPUs: turn on *use Dask* (`-dask`). A few settings are not available with Dask; WEKA then says so when training starts.

Unlike in cuML, the seed (`random_state`) of random forests is 1 by default, so that results can be repeated.

### Changes from version 0.1
`CuMLClassifier` and `CuMLDaskClassifier` are gone, and so are their options `-learner`, `-parameters`, `-py-command`, `-M`, `-server-name`, `-py-path` and `-continue-on-err`:

| Version 0.1 | Now |
|---|---|
| `CuMLClassifier -learner SVC -parameters "C=2.0, kernel='linear'"` | `CuMLSVC -C 2.0 -kernel linear` |
| `CuMLDaskClassifier -learner Ridge -parameters "alpha=0.5"` | `CuMLRidge -dask -alpha 0.5` |
| `-py-command /path/to/env/bin/python` | *Tools > wekaRAPIDS*, `weka.Run SetPythonEnvironment` or `WEKARAPIDS_PYTHON` |
| `CuMLDaskClassifier -learner CD` | `CuMLElasticNet -dask -alpha 0.0001 -l1_ratio 0.15` |

With Dask, Lasso and ElasticNet now have the same defaults as on a single GPU. To get the results of version 0.1, set `-alpha 0.0001 -l1_ratio 0.15` for `CuMLElasticNet`.

## Notes
On Java 24 and later, add `--enable-native-access=ALL-UNNAMED` to the `java` command to avoid a warning about native access.

## Mailing lists
* WEKA: wekalist@list.waikato.ac.nz
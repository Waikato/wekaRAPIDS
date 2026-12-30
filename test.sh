#!/bin/bash
# End-to-end run of most learners. Needs a GPU and the wekaRAPIDS package installed.
#   WEKA_CP  classpath with weka.jar and its dependencies
#   JAVA     java command (default: the one in the PATH)
#   WEKARAPIDS_PYTHON  python of the RAPIDS environment (default: found automatically)

: "${WEKA_CP:?set WEKA_CP to the classpath of WEKA}"

weka() {
    "${JAVA:-java}" "$1" -cp "$WEKA_CP" weka.Run "${@:2}"
}

weka -Xmx2g .MexicanHat -n 1000 -N 0.1 > MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLRandomForestRegressor -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLLinearRegression -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLMBSGDRegressor -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLSVR -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLLinearSVR -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLKernelRidge -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLLars -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLKNeighborsRegressor -split-percentage 80 -v -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLKNeighborsRegressor -split-percentage 80 -v -dask -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLRandomForestRegressor -split-percentage 80 -v -dask -t $(pwd)/MHReg.arff
# cuML's Dask versions of LinearRegression and Ridge don't support data with a single attribute, like this
#weka -Xmx48g weka.classifiers.rapids.CuMLLinearRegression -split-percentage 80 -v -dask -t $(pwd)/MHReg.arff
#weka -Xmx48g weka.classifiers.rapids.CuMLRidge -split-percentage 80 -v -dask -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLLasso -split-percentage 80 -v -dask -t $(pwd)/MHReg.arff
weka -Xmx48g weka.classifiers.rapids.CuMLElasticNet -split-percentage 80 -v -dask -t $(pwd)/MHReg.arff


weka -Xmx2g .RandomRBF -n 50 -a 1000 > RBFa50n1k.arff
# MultinomialNB and ComplementNB don't accept negative values
"${JAVA:-java}" -cp "$WEKA_CP" weka.filters.unsupervised.attribute.Normalize -c last -i RBFa50n1k.arff -o RBFa50n1kPos.arff
weka -Xmx48g weka.classifiers.rapids.CuMLLogisticRegression -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLMBSGDClassifier -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLMultinomialNB -split-percentage 80 -v -t $(pwd)/RBFa50n1kPos.arff
weka -Xmx48g weka.classifiers.rapids.CuMLComplementNB -split-percentage 80 -v -t $(pwd)/RBFa50n1kPos.arff
weka -Xmx48g weka.classifiers.rapids.CuMLBernoulliNB -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLGaussianNB -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLRandomForestClassifier -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLSVC -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLLinearSVC -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLKNeighborsClassifier -split-percentage 80 -v -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLKNeighborsClassifier -split-percentage 80 -v -dask -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLRandomForestClassifier -split-percentage 80 -v -dask -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLLogisticRegression -split-percentage 80 -v -dask -t $(pwd)/RBFa50n1k.arff
weka -Xmx48g weka.classifiers.rapids.CuMLMultinomialNB -split-percentage 80 -v -dask -t $(pwd)/RBFa50n1kPos.arff

rm MHReg.arff RBFa50n1k.arff RBFa50n1kPos.arff

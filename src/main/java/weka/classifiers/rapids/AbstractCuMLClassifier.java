/*
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

package weka.classifiers.rapids;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.rules.ZeroR;
import weka.core.*;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Remove;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.python.JepRuntime;
import weka.python.ModelHandle;
import weka.python.PythonMemoryException;
import weka.python.PythonRuntime;

import java.beans.Introspector;
import java.beans.PropertyDescriptor;
import java.lang.reflect.Method;
import java.util.Arrays;

/**
 * Shared base for WEKA classifiers that wrap one cuML estimator running in
 * embedded Python. Subclasses hold the estimator's settings; this class handles
 * general options, filtering, the lifetime of the model and turning predictions
 * into WEKA distributions.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLClassifier extends AbstractClassifier implements BatchPredictor, CapabilitiesHandler {

    private static final long serialVersionUID = -2468216391212334817L;

    /**
     * How to weight classes during training
     */
    public enum ClassWeight {none, balanced}

    /**
     * True if the supervised nominal to binary filter should be used
     */
    protected boolean m_useSupervisedNominalToBinary;

    /**
     * The nominal to binary filter
     */
    protected Filter m_nominalToBinary;

    /**
     * For replacing missing values
     */
    protected Filter m_replaceMissing = new ReplaceMissingValues();

    /**
     * Holds the textual description of the cuML learner
     */
    protected String m_learnerToString = "";

    /**
     * The model in python, or null if there is none
     */
    protected ModelHandle m_model;

    /**
     * Python code for predicting with the model. Kept from training, because the
     * settings may change afterwards.
     */
    private String m_predictScript;

    /**
     * True if the model predicts probabilities
     */
    private boolean m_predictsProbabilities;

    /**
     * True for nominal class labels that don't occur in the training data
     */
    protected boolean[] m_nominalEmptyClassIndexes;

    /**
     * Fall back to Zero R if there are no instances with non-missing class or
     * only the class is present in the data
     */
    protected ZeroR m_zeroR;

    /**
     * Class priors for use if there are numerical problems
     */
    protected double[] m_classPriors;

    /**
     * Batch prediction size (default: 100 instances)
     */
    protected String m_batchPredictSize = "100";

    // ------------------------------------------------------------------
    // Hooks for subclasses
    // ------------------------------------------------------------------

    /**
     * @return one or two sentences on the algorithm, for the user
     */
    protected abstract String description();

    /**
     * @return the cuML module of the estimator, such as "linear_model"
     */
    protected abstract String module();

    /**
     * @return true for a numeric class, false for a nominal one
     */
    protected abstract boolean isRegressor();

    /**
     * @return true if the estimator has predict_proba
     */
    protected boolean producesProbabilities() {
        return false;
    }

    /**
     * Add the current settings to the arguments of the cuML estimator.
     *
     * @throws WekaException if a setting is not usable
     */
    protected abstract void addArguments(CuMLArguments args) throws WekaException;

    /**
     * @return the class name of the cuML estimator
     */
    protected final String estimator() {
        Class<?> c = getClass();
        while (!c.getSimpleName().startsWith("CuML")) {
            c = c.getSuperclass(); // tests use subclasses
        }
        return c.getSimpleName().substring("CuML".length());
    }

    /**
     * Python code that creates the model in {@code modelVar} and prepares
     * {@code X} and {@code Y} for fitting. The base class appends the call to
     * {@code fit}.
     *
     * @param modelVar the python variable that will hold the model
     * @return python code
     * @throws WekaException if a setting is not usable
     */
    protected String trainScriptSetup(String modelVar) throws WekaException {
        CuMLArguments args = new CuMLArguments(false);
        addArguments(args);
        return "from cuml." + module() + " import " + estimator() + "\n"
                + modelVar + " = " + estimator() + "(" + args + ")\n";
    }

    /**
     * Python code that predicts {@code X} with the model in {@code modelVar}
     * and leaves the predictions in {@code preds}: one row per instance, as a
     * cuDF, CuPy, NumPy or Dask object.
     *
     * @param modelVar the python variable holding the model
     * @return python code
     */
    protected String predictScript(String modelVar) {
        return "preds = " + modelVar + (producesProbabilities() ? ".predict_proba" : ".predict") + "(X)\n";
    }

    // ------------------------------------------------------------------
    // Description, capabilities and options
    // ------------------------------------------------------------------

    /**
     * Global help info
     *
     * @return the global help info for this scheme
     */
    public String globalInfo() {
        return description() + "\n\nRuns on the GPU with " + estimator() + " of RAPIDS cuML. The settings have the "
                + "same names as in cuML's documentation: https://docs.rapids.ai/api/cuml/stable/";
    }

    /**
     * Get the capabilities of this learner. Doesn't look at the python
     * environment, because the GenericObjectEditor in the GUI calls this method
     * for every character typed in a text field.
     *
     * @return the capabilities of this scheme
     */
    @Override
    public Capabilities getCapabilities() {
        Capabilities result = super.getCapabilities();
        result.disableAll();
        result.enable(Capabilities.Capability.NUMERIC_ATTRIBUTES);
        result.enable(Capabilities.Capability.NOMINAL_ATTRIBUTES);
        result.enable(Capabilities.Capability.DATE_ATTRIBUTES);
        result.enable(Capabilities.Capability.MISSING_VALUES);
        result.enable(Capabilities.Capability.MISSING_CLASS_VALUES);
        if (isRegressor()) {
            result.enable(Capabilities.Capability.NUMERIC_CLASS);
        } else {
            result.enable(Capabilities.Capability.BINARY_CLASS);
            result.enable(Capabilities.Capability.NOMINAL_CLASS);
        }
        return result;
    }

    /**
     * Get whether to use the supervised version of nominal to binary
     *
     * @return true if supervised nominal to binary is to be used
     */
    @OptionMetadata(displayName = "Use supervised nominal to binary conversion",
            description = "Use supervised nominal to binary conversion of nominal attributes.",
            commandLineParamName = "S", commandLineParamSynopsis = "-S",
            commandLineParamIsFlag = true, displayOrder = 101)
    public boolean getUseSupervisedNominalToBinary() {
        return m_useSupervisedNominalToBinary;
    }

    /**
     * Set whether to use the supervised version of nominal to binary
     *
     * @param useSupervisedNominalToBinary true if supervised nominal to binary is
     *                                     to be used
     */
    public void setUseSupervisedNominalToBinary(boolean useSupervisedNominalToBinary) {
        m_useSupervisedNominalToBinary = useSupervisedNominalToBinary;
    }

    @Override
    public void setBatchSize(String size) {
        m_batchPredictSize = size;
    }

    @OptionMetadata(displayName = "Batch size", description = "The preferred "
            + "number of instances to transfer into python for prediction\n(if operating "
            + "in batch prediction mode). More or fewer instances than this will be "
            + "accepted.", commandLineParamName = "batch",
            commandLineParamSynopsis = "-batch <batch size>", displayOrder = 102)
    @Override
    public String getBatchSize() {
        return m_batchPredictSize;
    }

    /**
     * Sets the options. WEKA silently ignores true/false values and misspelled
     * names, and only prints a stack trace for bad numbers, so read those here.
     */
    @Override
    public void setOptions(String[] options) throws Exception {
        for (PropertyDescriptor p : Introspector.getBeanInfo(getClass(), AbstractClassifier.class)
                .getPropertyDescriptors()) {
            Method getter = p.getReadMethod();
            OptionMetadata option = getter == null ? null : getter.getAnnotation(OptionMetadata.class);
            if (option == null || option.commandLineParamIsFlag() || p.getPropertyType() == String.class) {
                continue;
            }
            String value = Utils.getOption(option.commandLineParamName(), options);
            if (!value.isEmpty()) {
                p.getWriteMethod().invoke(this, parse(option.commandLineParamName(), value, p.getPropertyType()));
            }
        }
        super.setOptions(options);
    }

    private static Object parse(String name, String value, Class<?> type) throws WekaException {
        String expected;
        if (type == boolean.class) {
            if (value.equals("true") || value.equals("false")) {
                return Boolean.valueOf(value);
            }
            expected = "true or false";
        } else if (type.isEnum()) {
            for (Object constant : type.getEnumConstants()) {
                if (constant.toString().equals(value)) {
                    return constant;
                }
            }
            expected = "one of " + Arrays.toString(type.getEnumConstants());
        } else {
            try {
                return type == int.class ? (Object) Integer.valueOf(value) : (Object) Double.valueOf(value);
            } catch (NumberFormatException e) {
                expected = type == int.class ? "a whole number" : "a number";
            }
        }
        throw new WekaException("The option -" + name + " must be " + expected + ", not '" + value + "'");
    }

    /**
     * Returns true, as we send entire test sets over to python for prediction
     *
     * @return true
     */
    @Override
    public boolean implementsMoreEfficientBatchPrediction() {
        return true;
    }

    // ------------------------------------------------------------------
    // Training and prediction
    // ------------------------------------------------------------------

    /**
     * Get python, starting it if necessary. Tests override this.
     *
     * @return the python runtime
     * @throws WekaException if the python environment is not usable
     */
    protected PythonRuntime runtime() throws WekaException {
        return JepRuntime.get();
    }

    /**
     * Run a task in python. If memory runs out, models of classifiers that are
     * no longer in use are freed and the task is tried once more.
     */
    private <T> T callPython(PythonRuntime.Task<T> task) throws Exception {
        try {
            return runtime().call(task);
        } catch (PythonMemoryException e) {
            if (!ModelHandle.collectUnreachable()) {
                throw e;
            }
            return runtime().call(task);
        }
    }

    /**
     * The full python training script: {@link #trainScriptSetup(String)}
     * followed by the call to {@code fit}.
     *
     * @param modelVar the python variable that will hold the model
     * @return python code
     * @throws WekaException if a setting is not usable
     */
    protected String buildTrainScript(String modelVar) throws WekaException {
        return trainScriptSetup(modelVar) + modelVar + ".fit(X.astype('float32'), Y.astype('"
                + (isRegressor() ? "float32" : "int32") + "'))\n";
    }

    /**
     * Build the classifier
     *
     * @param data set of instances serving as training data
     * @throws Exception if a problem occurs
     */
    @Override
    public void buildClassifier(Instances data) throws Exception {
        getCapabilities().testWithFail(data);
        m_zeroR = null;
        m_learnerToString = "";
        if (m_model != null) {
            m_model.release();
            m_model = null;
        }

        data = new Instances(data);
        data.deleteWithMissingClass();
        m_zeroR = new ZeroR();
        m_zeroR.buildClassifier(data);
        m_classPriors = data.numInstances() > 0
                ? m_zeroR.distributionForInstance(data.instance(0))
                : new double[data.classAttribute().numValues()];
        if (data.numInstances() == 0 || data.numAttributes() == 1) {
            if (data.numInstances() == 0) {
                System.err
                        .println("No instances with non-missing class - using ZeroR model");
            } else {
                System.err.println("Only the class attribute is present in "
                        + "the data - using ZeroR model");
            }
            return;
        }
        m_zeroR = null;

        if (data.classAttribute().isNominal()) {
            // check for empty classes
            AttributeStats stats = data.attributeStats(data.classIndex());
            m_nominalEmptyClassIndexes =
                    new boolean[data.classAttribute().numValues()];
            for (int i = 0; i < stats.nominalWeights.length; i++) {
                if (stats.nominalWeights[i] == 0) {
                    m_nominalEmptyClassIndexes[i] = true;
                }
            }
        }

        m_replaceMissing.setInputFormat(data);
        data = Filter.useFilter(data, m_replaceMissing);

        if (getUseSupervisedNominalToBinary()) {
            m_nominalToBinary =
                    new weka.filters.supervised.attribute.NominalToBinary();
        } else {
            m_nominalToBinary =
                    new weka.filters.unsupervised.attribute.NominalToBinary();
        }
        m_nominalToBinary.setInputFormat(data);
        data = Filter.useFilter(data, m_nominalToBinary);

        final Instances train = data;
        final ModelHandle model = new ModelHandle("weka_" + estimator(), runtime());
        try {
            final String script = buildTrainScript(model.variable());
            m_predictScript = predictScript(model.variable());
            m_predictsProbabilities = producesProbabilities();
            m_learnerToString = callPython(py -> {
                py.sendInstances(train);
                py.exec(script);
                return py.describe(model.variable());
            });
            m_model = model;
        } finally {
            if (m_model == null) {
                model.release();
            }
        }
    }

    private double[][] batchScoreWithZeroR(Instances insts) throws Exception {
        double[][] result = new double[insts.numInstances()][];

        for (int i = 0; i < insts.numInstances(); i++) {
            Instance current = insts.instance(i);
            result[i] = m_zeroR.distributionForInstance(current);
        }

        return result;
    }

    /**
     * Return the predicted probabilities for the supplied instance
     *
     * @param instance the instance to be classified
     * @return the predicted probabilities
     * @throws Exception if a problem occurs
     */
    @Override
    public double[] distributionForInstance(Instance instance) throws Exception {

        Instances temp = new Instances(instance.dataset(), 0);
        temp.add(instance);

        return distributionsForInstances(temp)[0];
    }

    /**
     * Return the predicted probabilities for the supplied instances
     *
     * @param insts the instances to get predictions for
     * @return the predicted probabilities for the supplied instances
     * @throws Exception if a problem occurs
     */
    @Override
    public double[][] distributionsForInstances(Instances insts)
            throws Exception {
        if (m_zeroR != null) {
            return batchScoreWithZeroR(insts);
        }
        if (m_model == null || !m_model.isLive()) {
            throw new WekaException("The cuML model of this classifier is not in memory. It is not stored in saved "
                    + "WEKA models, and is lost when WEKA exits. Please train the classifier again.");
        }

        insts = Filter.useFilter(insts, m_replaceMissing);
        insts = Filter.useFilter(insts, m_nominalToBinary);
        Attribute classAtt = insts.classAttribute();
        // remove the class attribute
        Remove r = new Remove();
        r.setAttributeIndices("" + (insts.classIndex() + 1));
        r.setInputFormat(insts);
        insts = Filter.useFilter(insts, r);
        insts.setClassIndex(-1);

        final Instances test = insts;
        final String script = m_predictScript;
        double[][] preds = callPython(py -> {
            py.sendInstances(test);
            py.exec(script);
            return py.getMatrix("preds");
        });
        if (preds.length != test.numInstances()) {
            throw new Exception("Learner did not return as many predictions as there are test instances");
        }
        return predictionsToDistributions(preds, classAtt, m_predictsProbabilities);
    }

    /**
     * Turn the predictions returned by python into WEKA distributions.
     *
     * @param preds    one row per instance: class probabilities, or a single
     *                 class index or numeric value
     * @param classAtt the class attribute
     * @param probabilities true if the predictions are class probabilities
     * @return one distribution per instance
     */
    protected double[][] predictionsToDistributions(double[][] preds, Attribute classAtt, boolean probabilities) {
        double[][] results = new double[preds.length][];
        for (int j = 0; j < preds.length; j++) {
            if (classAtt.isNumeric()) {
                results[j] = new double[]{preds[j][0]};
                continue;
            }
            double[] dist = new double[classAtt.numValues()];
            if (probabilities) {
                int k = 0;
                for (int i = 0; i < dist.length; i++) {
                    if (!m_nominalEmptyClassIndexes[i]) {
                        dist[i] = preds[j][k++];
                    }
                }
                try {
                    Utils.normalize(dist);
                } catch (IllegalArgumentException e) {
                    dist = m_classPriors;
                    System.err.println("WARNING: " + e.getMessage() + ". Predicting using class priors");
                }
            } else {
                dist[(int) preds[j][0]] = 1.0;
            }
            results[j] = dist;
        }
        return results;
    }

    /**
     * Get a textual description of this scheme
     *
     * @return a textual description of this scheme
     */
    public String toString() {
        if (m_zeroR != null) {
            return m_zeroR.toString();
        }
        if (m_learnerToString == null || m_learnerToString.length() == 0) {
            return getClass().getSimpleName() + ": model not built yet!";
        }
        return m_learnerToString;
    }
}

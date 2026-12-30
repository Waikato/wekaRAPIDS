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

import org.junit.Test;
import weka.classifiers.AbstractClassifier;
import weka.core.Attribute;
import weka.core.Capabilities;
import weka.core.OptionMetadata;
import weka.core.Utils;
import weka.core.WekaException;

import java.beans.Introspector;
import java.beans.PropertyDescriptor;
import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import java.util.TreeSet;

import static org.junit.Assert.*;

/**
 * Tests for the cuML wrappers that need no GPU and no Python: the generated
 * Python scripts, option handling, capabilities and the conversion of
 * predictions into WEKA distributions.
 */
public class CuMLOfflineTest {

    private static final String VAR = "model42";

    private static <T extends AbstractCuMLClassifier> T set(T c, String options) throws Exception {
        String[] split = Utils.splitOptions(options);
        c.setOptions(split);
        Utils.checkForRemainingOptions(split);
        return c;
    }

    private static String error(AbstractCuMLClassifier c, String options) throws Exception {
        try {
            set(c, options);
            c.buildTrainScript(VAR);
        } catch (WekaException e) {
            return e.getMessage();
        }
        throw new AssertionError("accepted: " + options);
    }

    // ---------------------------------------------------------------- scripts

    @Test
    public void singleGpuScripts() throws Exception {
        CuMLRidge c = set(new CuMLRidge(), "-alpha 0.5 -solver svd -max_iter 9");
        assertEquals("from cuml.linear_model import Ridge\n"
                        + "model42 = Ridge(alpha=0.5, fit_intercept=True, solver='svd', tol=1.0E-4, max_iter=9)\n"
                        + "model42.fit(X.astype('float32'), Y.astype('float32'))\n",
                c.buildTrainScript(VAR));
        assertEquals("preds = model42.predict(X)\n", c.predictScript(VAR));
    }

    @Test
    public void daskScripts() throws Exception {
        CuMLRidge c = set(new CuMLRidge(), "-dask");
        assertEquals("from cuml.dask.linear_model import Ridge\n"
                        + "import dask_cudf\n"
                        + "start_dask()\n"
                        + "model42 = Ridge(client=dask_client, alpha=1.0, fit_intercept=True, tol=1.0E-4, max_iter=None)\n"
                        + "X = dask_cudf.from_cudf(X, npartitions=len(dask_cluster.workers))\n"
                        + "Y = dask_cudf.from_cudf(Y, npartitions=len(dask_cluster.workers))\n"
                        + "model42.fit(X.astype('float32'), Y.astype('float32'))\n",
                c.buildTrainScript(VAR));
        assertEquals("import dask_cudf\n"
                        + "X = dask_cudf.from_cudf(X, npartitions=len(dask_cluster.workers))\n"
                        + "preds = model42.predict(X)\n",
                c.predictScript(VAR));
    }

    @Test
    public void someDaskLearnersNeedDaskArrays() throws Exception {
        for (AbstractCuMLClassifier c : new AbstractCuMLClassifier[]{
                set(new CuMLMultinomialNB(), "-dask"), set(new CuMLKNeighborsClassifier(), "-dask")}) {
            assertTrue(c.buildTrainScript(VAR).contains("dask_cluster.workers)).to_dask_array()\nmodel42.fit("));
            assertTrue(c.buildTrainScript(VAR).contains("Y.astype('int32')"));
            assertTrue(c.predictScript(VAR).contains(".to_dask_array()\n"));
        }
    }

    @Test
    public void probabilitiesOnlyWhereAvailable() throws Exception {
        assertTrue(new CuMLLogisticRegression().predictScript(VAR).contains(".predict_proba(X)"));
        assertTrue(set(new CuMLLogisticRegression(), "-dask").predictScript(VAR).contains(".predict(X)"));
        assertTrue(set(new CuMLRandomForestClassifier(), "-dask").predictScript(VAR).contains(".predict_proba(X)"));
        assertTrue(new CuMLSVC().predictScript(VAR).contains(".predict(X)"));
    }

    @Test
    public void daskLassoIsALasso() throws Exception {
        assertTrue(set(new CuMLLasso(), "-dask").buildTrainScript(VAR).contains("l1_ratio=1.0"));
        assertFalse(new CuMLLasso().buildTrainScript(VAR).contains("l1_ratio"));
    }

    @Test
    public void settingsThatDaskDoesNotSupportAreRefused() throws Exception {
        assertTrue(error(new CuMLKNeighborsClassifier(), "-dask -metric cosine").contains("metric = cosine"));
        assertTrue(error(new CuMLLinearRegression(), "-dask -positive true").contains("turn off Dask"));
        assertTrue(error(new CuMLElasticNet(), "-dask -solver qn").contains("turn off Dask"));
        assertTrue(error(new CuMLLogisticRegression(), "-dask -class_weight balanced").contains("turn off Dask"));
        set(new CuMLLinearRegression(), "-dask -algorithm eig").buildTrainScript(VAR);
    }

    @Test
    public void noneAndZeroBecomePythonNone() throws Exception {
        String script = set(new CuMLRandomForestClassifier(), "-class_weight none -max_depth 0 -max_leaf_nodes 5")
                .buildTrainScript(VAR);
        assertTrue(script, script.contains("class_weight=None") && script.contains("max_depth=None")
                && script.contains("max_leaf_nodes=5"));
    }

    @Test
    public void settingsThatAreNumbersOrNames() throws Exception {
        for (String ok : new String[]{"sqrt", "log2", "3", "0.5", "1.0", "1e-3"}) {
            String script = set(new CuMLRandomForestClassifier(), "-max_features " + ok).buildTrainScript(VAR);
            assertTrue(script, script.contains("max_features=" + ok + ",")
                    || script.contains("max_features='" + ok + "',"));
        }
        for (String bad : new String[]{"many", "-1", "1;import", "'"}) {
            CuMLRandomForestClassifier c = new CuMLRandomForestClassifier();
            c.setMaxFeatures(bad);
            assertTrue(error(c, "").contains("max_features"));
        }
    }

    // ---------------------------------------------------------------- options

    @Test
    public void everyClassIsTested() {
        Set<String> tested = new TreeSet<>();
        for (AbstractCuMLClassifier c : AllLearners.singleGpu()) {
            tested.add(c.getClass().getSimpleName() + ".java");
        }
        Set<String> existing = new TreeSet<>(Arrays.asList(new File("src/main/java/weka/classifiers/rapids")
                .list((dir, name) -> name.startsWith("CuML") && !name.equals("CuMLArguments.java"))));
        assertEquals(existing, tested);
        assertEquals(10, AllLearners.dask().size());
    }

    @Test
    public void optionsRoundTripForEverySetting() throws Exception {
        for (AbstractCuMLClassifier c : AllLearners.all()) {
            for (PropertyDescriptor p : Introspector.getBeanInfo(c.getClass()).getPropertyDescriptors()) {
                Object value = p.getReadMethod() == null || p.getWriteMethod() == null
                        || p.getReadMethod().getAnnotation(OptionMetadata.class) == null ? null
                        : p.getReadMethod().invoke(c);
                if (value instanceof Boolean) {
                    p.getWriteMethod().invoke(c, !(Boolean) value);
                } else if (value instanceof Enum) {
                    Object[] all = value.getClass().getEnumConstants();
                    p.getWriteMethod().invoke(c, all[all.length - 1]);
                } else if (value instanceof Integer) {
                    p.getWriteMethod().invoke(c, (Integer) value - 3);
                } else if (value instanceof Double) {
                    p.getWriteMethod().invoke(c, (Double) value - 3.5);
                }
            }
            String[] options = c.getOptions();
            AbstractCuMLClassifier copy = c.getClass().newInstance();
            copy.setOptions(options.clone());
            assertEquals(AllLearners.name(c), Arrays.asList(options), Arrays.asList(copy.getOptions()));
        }
    }

    @Test
    public void everySettingHasItsOwnOptionAndDescription() throws Exception {
        for (AbstractCuMLClassifier c : AllLearners.singleGpu()) {
            Set<String> names = new HashSet<>();
            for (PropertyDescriptor p : Introspector.getBeanInfo(c.getClass(), AbstractClassifier.class)
                    .getPropertyDescriptors()) {
                OptionMetadata o = p.getReadMethod() == null ? null
                        : p.getReadMethod().getAnnotation(OptionMetadata.class);
                if (o != null) {
                    // a single letter could clash with the options of weka.classifiers.Evaluation
                    assertTrue(o.commandLineParamName(), o.commandLineParamName().matches("..+|C|S"));
                    assertTrue(o.commandLineParamName(), names.add(o.commandLineParamName()));
                    assertFalse(o.description().isEmpty());
                }
            }
            assertTrue(c.globalInfo().length() > 100);
        }
    }

    @Test
    public void badValuesAreReported() throws Exception {
        assertTrue(error(new CuMLRidge(), "-fit_intercept no").contains("true or false"));
        assertTrue(error(new CuMLRidge(), "-solver magic").contains("cholesky"));
        assertTrue(error(new CuMLRidge(), "-alpha big").contains("a number"));
        assertTrue(error(new CuMLRidge(), "-max_iter 1.5").contains("a whole number"));
        assertTrue(error(new CuMLRidge(), "-alpha NaN").contains("finite"));
    }

    @Test
    public void falseIsUnderstood() throws Exception {
        assertFalse(set(new CuMLRidge(), "-fit_intercept false").getFitIntercept());
    }

    // ---------------------------------------------------------- capabilities

    @Test
    public void capabilitiesFollowTheLearnerType() {
        for (AbstractCuMLClassifier c : AllLearners.singleGpu()) {
            Capabilities caps = c.getCapabilities();
            assertEquals(c.isRegressor(), caps.handles(Capabilities.Capability.NUMERIC_CLASS));
            assertEquals(!c.isRegressor(), caps.handles(Capabilities.Capability.NOMINAL_CLASS));
        }
    }

    @Test
    public void toStringBeforeTrainingNamesTheClass() {
        assertEquals("CuMLSVC: model not built yet!", new CuMLSVC().toString());
    }

    // ------------------------------------------------------------ predictions

    private static Attribute nominalClass(String... values) {
        return new Attribute("class", new ArrayList<>(Arrays.asList(values)));
    }

    @Test
    public void probabilitiesSkipEmptyClassesAndAreNormalised() {
        AbstractCuMLClassifier c = new CuMLGaussianNB();
        c.m_nominalEmptyClassIndexes = new boolean[]{false, true, false};
        double[][] d = c.predictionsToDistributions(new double[][]{{1, 3}}, nominalClass("a", "b", "c"), true);
        assertArrayEquals(new double[]{0.25, 0.0, 0.75}, d[0], 1e-9);
    }

    @Test
    public void zeroProbabilitiesFallBackToClassPriors() {
        AbstractCuMLClassifier c = new CuMLGaussianNB();
        c.m_nominalEmptyClassIndexes = new boolean[]{false, false};
        c.m_classPriors = new double[]{0.6, 0.4};
        assertArrayEquals(new double[]{0.6, 0.4},
                c.predictionsToDistributions(new double[][]{{0, 0}}, nominalClass("a", "b"), true)[0], 1e-9);
    }

    @Test
    public void hardLabelsBecomeOneHotDistributions() {
        double[][] d = new CuMLSVC().predictionsToDistributions(new double[][]{{2}, {0}},
                nominalClass("a", "b", "c"), false);
        assertArrayEquals(new double[]{0, 0, 1}, d[0], 0);
        assertArrayEquals(new double[]{1, 0, 0}, d[1], 0);
    }

    @Test
    public void regressionValuesPassThrough() {
        double[][] d = new CuMLRidge().predictionsToDistributions(new double[][]{{1.5}, {-2.25}},
                new Attribute("y"), false);
        assertArrayEquals(new double[]{1.5}, d[0], 0);
        assertArrayEquals(new double[]{-2.25}, d[1], 0);
    }
}

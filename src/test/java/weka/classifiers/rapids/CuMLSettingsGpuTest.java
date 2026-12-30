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
import org.junit.runner.RunWith;
import org.junit.runners.Parameterized;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.OptionMetadata;

import java.beans.Introspector;
import java.beans.PropertyDescriptor;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.Assert.assertTrue;

/**
 * Trains every learner with other values of each of its settings. cuML must
 * accept them, and with Dask, they must either have the same effect as on a
 * single GPU or be refused with a clear message.
 */
@RunWith(Parameterized.class)
public class CuMLSettingsGpuTest {

    @Parameterized.Parameters
    public static List<Object[]> learners() {
        List<Object[]> result = new ArrayList<>();
        for (AbstractCuMLClassifier c : AllLearners.singleGpu()) {
            result.add(new Object[]{c});
        }
        return result;
    }

    private final AbstractCuMLClassifier m_classifier;
    private final Instances m_train;
    private final Instances m_test;

    public CuMLSettingsGpuTest(AbstractCuMLClassifier classifier) {
        m_classifier = classifier;
        m_train = data(1);
        m_test = data(2);
    }

    /**
     * Noisy data with one rare class, so that settings like class_weight make a
     * difference.
     */
    private Instances data(long seed) {
        Instances data = AllLearners.data(!m_classifier.isRegressor(), seed);
        if (data.classAttribute().isNominal()) {
            Random r = new Random(seed);
            for (Instance inst : data) {
                inst.setValue(0, r.nextInt(10));
                inst.setValue(1, r.nextInt(10));
                inst.setClassValue(inst.value(0) - inst.value(1) + 3 * r.nextGaussian() > 5 ? 1 : 0);
            }
        }
        return data;
    }

    /**
     * Settings that are not passed to cuML, or have no effect on the model
     */
    private static final List<String> OTHERS = Arrays.asList("dask", "S", "batch");

    private static List<Object> otherValues(String name, Object value) {
        List<Object> result = new ArrayList<>();
        if (value instanceof Boolean) {
            result.add(!(Boolean) value);
        } else if (value instanceof Enum) {
            result.addAll(Arrays.asList(value.getClass().getEnumConstants()));
            result.remove(value);
        } else if (value instanceof Integer) {
            int v = (Integer) value;
            result.add(v <= 0 ? 7 : v * 2);
        } else if (value instanceof Double) {
            double v = (Double) value;
            result.add(v == 0 ? 0.01 : v / 2);
        } else if (name.equals("max_features")) {
            result.addAll(Arrays.asList("sqrt", "log2", "2", "0.7"));
        } else {
            result.addAll(Arrays.asList("auto", "0.3"));
        }
        return result;
    }

    private double[] predictions(boolean dask) throws Exception {
        if (m_classifier instanceof AbstractCuMLDaskClassifier) {
            ((AbstractCuMLDaskClassifier) m_classifier).setUseDask(dask);
        }
        m_classifier.buildClassifier(m_train);
        double[] result = new double[m_test.numInstances()];
        double[][] dists = m_classifier.distributionsForInstances(m_test);
        for (int i = 0; i < result.length; i++) {
            // Dask versions without probabilities return only 0 and 1
            result[i] = m_classifier.isRegressor() ? dists[i][0] : weka.core.Utils.maxIndex(dists[i]);
        }
        return result;
    }

    private void check(String setting) throws Exception {
        double[] single;
        try {
            single = predictions(false);
        } catch (Exception e) {
            throw new Exception(setting + ": " + e.getMessage(), e);
        }
        if (!(m_classifier instanceof AbstractCuMLDaskClassifier)) {
            return;
        }
        double[] dask;
        try {
            dask = predictions(true);
        } catch (Exception e) {
            assertTrue(setting + " with Dask: " + e.getMessage(), e.getMessage().contains("turn off Dask"));
            System.out.println(setting + ": refused with Dask");
            return;
        }
        int different = 0;
        for (int i = 0; i < single.length; i++) {
            different += Math.abs(single[i] - dask[i]) > 0.02 ? 1 : 0;
        }
        // nearest neighbours at practically the same distance can be swapped
        assertTrue(setting + ": " + different + " predictions differ with Dask", different <= single.length / 100);
    }

    @Test
    public void everySettingWorks() throws Exception {
        String name = m_classifier.getClass().getSimpleName();
        check(name);
        int count = 0;
        for (PropertyDescriptor p : Introspector.getBeanInfo(m_classifier.getClass()).getPropertyDescriptors()) {
            OptionMetadata option = p.getReadMethod() == null || p.getWriteMethod() == null ? null
                    : p.getReadMethod().getAnnotation(OptionMetadata.class);
            if (option == null || OTHERS.contains(option.commandLineParamName())) {
                continue;
            }
            Object original = p.getReadMethod().invoke(m_classifier);
            for (Object value : otherValues(option.commandLineParamName(), original)) {
                p.getWriteMethod().invoke(m_classifier, value);
                check(name + " -" + option.commandLineParamName() + " " + value);
                count++;
            }
            p.getWriteMethod().invoke(m_classifier, original);
        }
        System.out.println(name + ": " + count + " values");
        assertTrue(count > 0);
    }
}

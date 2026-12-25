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
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.SerializedObject;
import weka.core.WekaException;
import weka.python.FakeRuntime;
import weka.python.PythonMemoryException;
import weka.python.PythonRuntime;

import java.util.ArrayList;
import java.util.Arrays;

import static org.junit.Assert.*;

/**
 * Tests training, prediction and the lifetime of models against a fake Python.
 */
public class CuMLRuntimeOfflineTest {

    private static FakeRuntime s_python;

    public static class TestClassifier extends CuMLRandomForestClassifier {
        private static final long serialVersionUID = 1L;

        @Override
        protected PythonRuntime runtime() {
            return s_python;
        }
    }

    private final Instances m_data = data();

    private static Instances data() {
        s_python = new FakeRuntime();
        Instances data = new Instances("d", new ArrayList<>(Arrays.asList(
                new Attribute("a"), new Attribute("n", Arrays.asList("p", "q", "r")),
                new Attribute("class", Arrays.asList("x", "y")))), 0);
        data.setClassIndex(2);
        for (int i = 0; i < 6; i++) {
            data.add(new DenseInstance(1, new double[]{i, i % 3, i % 2}));
        }
        return data;
    }

    private TestClassifier trained() throws Exception {
        TestClassifier c = new TestClassifier();
        c.buildClassifier(m_data);
        return c;
    }

    private static String modelName(TestClassifier c) {
        return c.m_model.variable();
    }

    private static void assertFreed(int count) throws InterruptedException {
        for (int i = 0; i < 100 && s_python.numFreed() < count; i++) {
            System.gc();
            Thread.sleep(20);
        }
        assertEquals(count, s_python.numFreed());
    }

    private void assertAsksForRetraining(TestClassifier c) throws Exception {
        try {
            c.distributionsForInstances(m_data);
            fail();
        } catch (WekaException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("train the classifier again"));
        }
    }

    @Test
    public void trainsAndPredicts() throws Exception {
        TestClassifier c = trained();
        assertEquals("description of the model", c.toString());
        assertEquals("nominal attributes are binarised", 5, s_python.sent.get(0).numAttributes());
        assertArrayEquals(new double[]{0.25, 0.75}, c.distributionsForInstances(m_data)[5], 1e-9);
        assertEquals("the class is not sent for prediction", 4, s_python.sent.get(1).numAttributes());
        assertTrue(s_python.scripts.get(1).contains(modelName(c) + ".predict_proba(X)"));
    }

    @Test
    public void usesZeroRWithoutPython() throws Exception {
        Instances classOnly = new Instances(m_data);
        classOnly.deleteAttributeAt(0);
        classOnly.deleteAttributeAt(0);
        TestClassifier c = new TestClassifier();
        c.buildClassifier(classOnly);
        c.distributionForInstance(classOnly.instance(0));
        assertTrue(s_python.scripts.isEmpty());
    }

    @Test
    public void retrainingFreesTheOldModel() throws Exception {
        TestClassifier c = trained();
        String old = modelName(c);
        c.buildClassifier(m_data);
        assertEquals(Arrays.asList(old), s_python.freed);
        assertNotEquals(old, modelName(c));
    }

    @Test
    public void failedTrainingFreesTheModel() throws Exception {
        s_python.failures.add(new WekaException("bad parameter"));
        TestClassifier c = new TestClassifier();
        try {
            c.buildClassifier(m_data);
            fail();
        } catch (WekaException e) {
            assertEquals("bad parameter", e.getMessage());
        }
        assertEquals(1, s_python.numFreed());
        assertAsksForRetraining(c);
    }

    @Test
    public void unusedModelsAreFreed() throws Exception {
        trained();
        assertFreed(1);
    }

    @Test
    public void copiesShareTheModel() throws Exception {
        TestClassifier c = trained();
        TestClassifier copy = (TestClassifier) AbstractClassifier.makeCopy(c);
        assertEquals(modelName(c), modelName(copy));
        c.buildClassifier(m_data);
        assertEquals("the copy still needs the first model", 0, s_python.numFreed());
        copy.distributionsForInstances(m_data);
        copy.buildClassifier(m_data);
        assertEquals(1, s_python.numFreed());
    }

    @Test
    public void savedModelsAskForRetraining() throws Exception {
        TestClassifier c = trained();
        SerializedObject saved = new SerializedObject(c);
        c.buildClassifier(m_data); // frees the model, as exiting WEKA would
        assertAsksForRetraining((TestClassifier) saved.getObject());
    }

    @Test
    public void retriesOnceMemoryOfUnusedModelsIsFreed() throws Exception {
        trained();
        s_python.failures.add(new PythonMemoryException("out of memory"));
        trained();
        assertEquals("first model, failed attempt, retry", 3, s_python.scripts.size());
    }

    @Test
    public void reportsOutOfMemoryWhenNothingCanBeFreed() throws Exception {
        TestClassifier keep = trained();
        s_python.failures.add(new PythonMemoryException("out of memory"));
        try {
            trained();
            fail();
        } catch (PythonMemoryException e) {
            assertEquals(2, s_python.scripts.size());
        }
        keep.distributionsForInstances(m_data);
    }

    @Test
    public void settingsChangedAfterTrainingDontAffectPrediction() throws Exception {
        TestClassifier c = trained();
        c.setUseDask(true);
        c.distributionsForInstances(m_data);
        assertFalse(s_python.scripts.get(1).contains("dask"));
    }
}

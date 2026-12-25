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
import weka.classifiers.Evaluation;
import weka.core.Instances;

import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.assertTrue;

/**
 * Trains every learner on an easy problem and checks that it learned something.
 */
@RunWith(Parameterized.class)
public class CuMLLearnersGpuTest {

    @Parameterized.Parameters
    public static List<Object[]> learners() {
        List<Object[]> result = new ArrayList<>();
        for (AbstractCuMLClassifier c : AllLearners.all()) {
            result.add(new Object[]{c});
        }
        return result;
    }

    private final AbstractCuMLClassifier m_classifier;

    public CuMLLearnersGpuTest(AbstractCuMLClassifier classifier) {
        m_classifier = classifier;
    }

    @Test
    public void learns() throws Exception {
        String name = AllLearners.name(m_classifier);
        boolean nominal = !m_classifier.isRegressor();
        Instances train = AllLearners.data(nominal, 1);
        try {
            m_classifier.buildClassifier(train);
        } catch (Exception e) {
            throw new Exception(name + ": " + e.getMessage(), e);
        }
        Evaluation eval = new Evaluation(train);
        eval.evaluateModel(m_classifier, AllLearners.data(nominal, 2));
        double quality = nominal ? eval.pctCorrect() / 100 : eval.correlationCoefficient();
        System.out.println(name + " " + quality);
        assertTrue(name + " " + quality, quality > 0.8);
    }
}

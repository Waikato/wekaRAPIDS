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

import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Every classifier of this package, and data they can all learn from.
 */
final class AllLearners {

    private AllLearners() {
    }

    static List<AbstractCuMLClassifier> singleGpu() {
        return Arrays.asList(
                new CuMLLinearRegression(),
                new CuMLRidge(),
                new CuMLLasso(),
                new CuMLElasticNet(),
                new CuMLLars(),
                new CuMLKernelRidge(),
                new CuMLLogisticRegression(),
                new CuMLMBSGDClassifier(),
                new CuMLMBSGDRegressor(),
                new CuMLMultinomialNB(),
                new CuMLComplementNB(),
                new CuMLBernoulliNB(),
                new CuMLGaussianNB(),
                new CuMLRandomForestClassifier(),
                new CuMLRandomForestRegressor(),
                new CuMLSVC(),
                new CuMLSVR(),
                new CuMLLinearSVC(),
                new CuMLLinearSVR(),
                new CuMLKNeighborsClassifier(),
                new CuMLKNeighborsRegressor());
    }

    /**
     * Those with a Dask version, set to use it.
     */
    static List<AbstractCuMLDaskClassifier> dask() {
        List<AbstractCuMLDaskClassifier> result = new ArrayList<>();
        for (AbstractCuMLClassifier c : singleGpu()) {
            if (c instanceof AbstractCuMLDaskClassifier) {
                AbstractCuMLDaskClassifier d = (AbstractCuMLDaskClassifier) c;
                d.setUseDask(true);
                result.add(d);
            }
        }
        return result;
    }

    static List<AbstractCuMLClassifier> all() {
        List<AbstractCuMLClassifier> result = new ArrayList<>(singleGpu());
        result.addAll(dask());
        return result;
    }

    static String name(AbstractCuMLClassifier c) {
        boolean dask = c instanceof AbstractCuMLDaskClassifier && ((AbstractCuMLDaskClassifier) c).getUseDask();
        return c.getClass().getSimpleName() + (dask ? " -dask" : "");
    }

    /**
     * Attributes are not negative, because MultinomialNB and ComplementNB need
     * counts. Numeric classes are positive, as some split criteria need.
     */
    static Instances data(boolean nominal, long seed) {
        Attribute y = nominal ? new Attribute("y", Arrays.asList("a", "b")) : new Attribute("y");
        Instances data = new Instances("d", new ArrayList<>(Arrays.asList(
                new Attribute("x0"), new Attribute("x1"), new Attribute("x2"), y)), 0);
        data.setClassIndex(3);
        Random r = new Random(seed);
        for (int i = 0; i < 400; i++) {
            double[] x = {r.nextInt(10), r.nextInt(10), r.nextDouble(), 0};
            if (nominal) {
                x[3] = i % 2;
                x[i % 2] = 0;
            } else {
                x[3] = 3 * x[0] - 2 * x[1] + x[2] + 20;
            }
            data.add(new DenseInstance(1, x));
        }
        return data;
    }
}

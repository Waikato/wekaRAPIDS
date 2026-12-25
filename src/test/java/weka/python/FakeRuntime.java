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

package weka.python;

import weka.core.Instances;

import java.util.ArrayList;
import java.util.List;

/**
 * Records what a classifier does in Python, and returns canned predictions.
 */
public class FakeRuntime implements PythonRuntime {

    public final List<String> scripts = new ArrayList<>();
    public final List<Instances> sent = new ArrayList<>();
    public final List<String> freed = new ArrayList<>();

    /**
     * The predicted row for every instance
     */
    public double[] prediction = {0.25, 0.75};

    /**
     * Thrown by the next scripts, one each
     */
    public final List<Exception> failures = new ArrayList<>();

    private final Session m_session = new Session() {
        @Override
        public void sendInstances(Instances data) {
            sent.add(data);
        }

        @Override
        public void exec(String script) throws Exception {
            scripts.add(script);
            if (!failures.isEmpty()) {
                throw failures.remove(0);
            }
        }

        @Override
        public String describe(String variable) {
            return "description of the model";
        }

        @Override
        public double[][] getMatrix(String variable) {
            double[][] result = new double[sent.get(sent.size() - 1).numInstances()][];
            for (int i = 0; i < result.length; i++) {
                result[i] = prediction.clone();
            }
            return result;
        }
    };

    @Override
    public <T> T call(Task<T> task) throws Exception {
        return task.run(m_session);
    }

    @Override
    public synchronized void free(String variable) {
        freed.add(variable);
    }

    public synchronized int numFreed() {
        return freed.size();
    }
}

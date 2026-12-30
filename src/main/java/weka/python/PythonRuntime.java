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

/**
 * Access to the Python interpreter that holds the cuML models. The classifiers
 * use only this interface, so they can be tested without Python.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public interface PythonRuntime {

    /**
     * Work to be done in Python.
     */
    interface Task<T> {
        T run(Session py) throws Exception;
    }

    /**
     * What a {@link Task} can do. Only valid while the task is running.
     */
    interface Session {

        /**
         * Defines {@code X}, a float32 cuDF DataFrame of all attributes except
         * the class, and {@code Y}, a cuDF Series of the class (or None).
         */
        void sendInstances(Instances data) throws Exception;

        /**
         * Runs a script. A Python exception is thrown as a WekaException;
         * output on stderr is not an error.
         */
        void exec(String script) throws Exception;

        /**
         * @return the result of {@code str(variable)}
         */
        String describe(String variable) throws Exception;

        /**
         * Fetches a one- or two-dimensional array, cuDF or Dask object.
         *
         * @return one array per row
         */
        double[][] getMatrix(String variable) throws Exception;
    }

    /**
     * Runs a task and waits for it. Tasks never overlap: {@code X}, {@code Y}
     * and {@code preds} belong to the running task and are cleared after it.
     *
     * @throws PythonMemoryException if Python ran out of (GPU) memory
     */
    <T> T call(Task<T> task) throws Exception;

    /**
     * Deletes a variable some time after all tasks submitted so far.
     */
    void free(String variable);
}

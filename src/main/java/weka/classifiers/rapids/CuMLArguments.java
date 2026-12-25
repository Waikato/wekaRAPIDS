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

import weka.core.WekaException;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Collects the arguments for the constructor of a cuML estimator, as Python code.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
final class CuMLArguments {

    private final boolean m_dask;

    private final List<String> m_arguments = new ArrayList<>();

    /**
     * @param dask true if the estimator is the Dask version
     */
    CuMLArguments(boolean dask) {
        m_dask = dask;
    }

    boolean isDask() {
        return m_dask;
    }

    CuMLArguments add(String name, int value) {
        return addCode(name, Integer.toString(value));
    }

    CuMLArguments add(String name, double value) throws WekaException {
        if (Double.isNaN(value) || Double.isInfinite(value)) {
            throw new WekaException("The setting " + name + " must be a finite number");
        }
        return addCode(name, Double.toString(value));
    }

    CuMLArguments add(String name, boolean value) {
        return addCode(name, value ? "True" : "False");
    }

    /**
     * Add one of a fixed set of names; "none" becomes None.
     */
    CuMLArguments add(String name, Enum<?> value) {
        return addCode(name, value.name().equals("none") ? "None" : "'" + value.name() + "'");
    }

    /**
     * Add a number for which 0 means that there is no limit or value.
     */
    CuMLArguments addUnlessZero(String name, double value) throws WekaException {
        if (value == 0) {
            return addCode(name, "None");
        }
        return value == Math.rint(value) && Math.abs(value) < Integer.MAX_VALUE
                ? add(name, (int) value) : add(name, value);
    }

    /**
     * Add text that is either a number or one of the given names.
     */
    CuMLArguments addNumberOrName(String name, String value, String... names) throws WekaException {
        String text = value.trim();
        if (Arrays.asList(names).contains(text)) {
            return addCode(name, "'" + text + "'");
        }
        // whole numbers and fractions can have different meanings, so keep the text
        if (text.matches("\\d+") || text.matches("(\\d+\\.\\d*|\\.\\d+|\\d+)([eE][-+]?\\d+)?")) {
            return addCode(name, text.matches("0\\d+") ? text.replaceFirst("^0+(?=\\d)", "") : text);
        }
        throw new WekaException("The setting " + name + " must be a number or one of " + Arrays.toString(names)
                + ", not '" + value + "'");
    }

    /**
     * Check a setting that cuML's Dask version rejects or, worse, ignores. The
     * caller adds it only if this returns true.
     *
     * @param value   the current value
     * @param allowed the values that match what the Dask version does
     * @return true if the estimator is not the Dask version
     * @throws WekaException if it is, and the value is not allowed
     */
    boolean singleGpuOnly(String name, Object value, Object... allowed) throws WekaException {
        if (m_dask && !Arrays.asList(allowed).contains(value)) {
            throw new WekaException("cuML doesn't support " + name + " = " + value
                    + " with Dask. Set it to " + allowed[0] + ", or turn off Dask.");
        }
        return !m_dask;
    }

    private CuMLArguments addCode(String name, String code) {
        m_arguments.add(name + "=" + code);
        return this;
    }

    @Override
    public String toString() {
        return String.join(", ", m_arguments);
    }
}

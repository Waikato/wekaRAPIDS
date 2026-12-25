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

import weka.core.OptionMetadata;
import weka.core.WekaException;

/**
 * WEKA wrapper for cuML's SVR.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLSVR extends AbstractCuMLSVM {

    private static final long serialVersionUID = 3317642326897129L;

    private double m_epsilon = 0.1;

    @Override
    protected String description() {
        return "Support vector machine for regression, with kernels.";
    }

    @Override
    protected String module() {
        return "svm";
    }

    @Override
    protected boolean isRegressor() {
        return true;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        super.addArguments(args);
        args.add("epsilon", m_epsilon);
    }

    @OptionMetadata(displayName = "epsilon",
            description = "Errors smaller than this are ignored.",
            commandLineParamName = "epsilon", commandLineParamSynopsis = "-epsilon <number>",
            displayOrder = 1)
    public double getEpsilon() {
        return m_epsilon;
    }

    public void setEpsilon(double epsilon) {
        m_epsilon = epsilon;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLSVR(), args);
    }
}

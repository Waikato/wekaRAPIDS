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
 * WEKA wrapper for cuML's Lars.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLLars extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 511130222386074L;

    private boolean m_fitIntercept = true;
    private int m_numNonzeroCoefs = 500;

    @Override
    protected String description() {
        return "Least angle regression: adds attributes to a linear model one at a time.";
    }

    @Override
    protected String module() {
        return "linear_model";
    }

    @Override
    protected boolean isRegressor() {
        return true;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("fit_intercept", m_fitIntercept);
        args.add("n_nonzero_coefs", m_numNonzeroCoefs);
    }

    @OptionMetadata(displayName = "fit_intercept",
            description = "Fit an intercept. Turn off only if the data is centered already.",
            commandLineParamName = "fit_intercept", commandLineParamSynopsis = "-fit_intercept <true|false>",
            displayOrder = 1)
    public boolean getFitIntercept() {
        return m_fitIntercept;
    }

    public void setFitIntercept(boolean fitIntercept) {
        m_fitIntercept = fitIntercept;
    }

    @OptionMetadata(displayName = "n_nonzero_coefs",
            description = "Maximum number of attributes in the model.",
            commandLineParamName = "n_nonzero_coefs",
            commandLineParamSynopsis = "-n_nonzero_coefs <whole number>",
            displayOrder = 2)
    public int getNumNonzeroCoefs() {
        return m_numNonzeroCoefs;
    }

    public void setNumNonzeroCoefs(int numNonzeroCoefs) {
        m_numNonzeroCoefs = numNonzeroCoefs;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLLars(), args);
    }
}

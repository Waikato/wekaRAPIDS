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
 * WEKA wrapper for cuML's LinearRegression.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLLinearRegression extends AbstractCuMLDaskClassifier {

    private static final long serialVersionUID = 888137798405409L;

    public enum Algorithm {auto, eig, svd, cholesky, qr, lsmr}

    private boolean m_fitIntercept = true;
    private boolean m_positive = false;
    private Algorithm m_algorithm = Algorithm.auto;

    @Override
    protected String description() {
        return "Linear regression: fits a linear function by least squares.";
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
        if (args.singleGpuOnly("positive", m_positive, false)) {
            args.add("positive", m_positive);
        }
        if (args.singleGpuOnly("algorithm", m_algorithm, Algorithm.auto, Algorithm.eig)) {
            args.add("algorithm", m_algorithm);
        }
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

    @OptionMetadata(displayName = "positive",
            description = "Allow only coefficients that are not negative.",
            commandLineParamName = "positive", commandLineParamSynopsis = "-positive <true|false>",
            displayOrder = 2)
    public boolean getPositive() {
        return m_positive;
    }

    public void setPositive(boolean positive) {
        m_positive = positive;
    }

    @OptionMetadata(displayName = "algorithm",
            description = "The algorithm for solving the least squares problem.",
            commandLineParamName = "algorithm",
            commandLineParamSynopsis = "-algorithm <auto|eig|svd|cholesky|qr|lsmr>",
            displayOrder = 3)
    public Algorithm getAlgorithm() {
        return m_algorithm;
    }

    public void setAlgorithm(Algorithm algorithm) {
        m_algorithm = algorithm;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLLinearRegression(), args);
    }
}

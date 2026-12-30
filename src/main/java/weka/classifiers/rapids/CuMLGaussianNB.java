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
 * WEKA wrapper for cuML's GaussianNB.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLGaussianNB extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 419946499835727L;

    private double m_varSmoothing = 1e-9;

    @Override
    protected String description() {
        return "Gaussian naive Bayes: assumes that numeric attributes are normally distributed in each class.";
    }

    @Override
    protected String module() {
        return "naive_bayes";
    }

    @Override
    protected boolean isRegressor() {
        return false;
    }

    @Override
    protected boolean producesProbabilities() {
        return true;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("var_smoothing", m_varSmoothing);
    }

    @OptionMetadata(displayName = "var_smoothing",
            description = "Added to the variances for numerical stability, as a fraction of the largest variance.",
            commandLineParamName = "var_smoothing", commandLineParamSynopsis = "-var_smoothing <number>",
            displayOrder = 1)
    public double getVarSmoothing() {
        return m_varSmoothing;
    }

    public void setVarSmoothing(double varSmoothing) {
        m_varSmoothing = varSmoothing;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLGaussianNB(), args);
    }
}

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
 * WEKA wrapper for cuML's LinearSVR.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLLinearSVR extends AbstractCuMLLinearSVM {

    private static final long serialVersionUID = 1009286129849313L;

    public enum Loss {epsilon_insensitive, squared_epsilon_insensitive}

    private Loss m_loss = Loss.epsilon_insensitive;
    private double m_epsilon = 0;

    public CuMLLinearSVR() {
        super(Penalty.l1);
    }

    @Override
    protected String description() {
        return "Linear support vector machine for regression. Faster than SVR on large data.";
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
        args.add("loss", m_loss);
        args.add("epsilon", m_epsilon);
    }

    @OptionMetadata(displayName = "loss",
            description = "The errors to minimise.",
            commandLineParamName = "loss",
            commandLineParamSynopsis = "-loss <epsilon_insensitive|squared_epsilon_insensitive>",
            displayOrder = 1)
    public Loss getLoss() {
        return m_loss;
    }

    public void setLoss(Loss loss) {
        m_loss = loss;
    }

    @OptionMetadata(displayName = "epsilon",
            description = "Errors smaller than this are ignored.",
            commandLineParamName = "epsilon", commandLineParamSynopsis = "-epsilon <number>",
            displayOrder = 20)
    public double getEpsilon() {
        return m_epsilon;
    }

    public void setEpsilon(double epsilon) {
        m_epsilon = epsilon;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLLinearSVR(), args);
    }
}

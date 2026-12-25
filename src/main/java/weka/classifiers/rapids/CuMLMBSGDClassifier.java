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
 * WEKA wrapper for cuML's MBSGDClassifier.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLMBSGDClassifier extends AbstractCuMLMBSGD {

    private static final long serialVersionUID = 925762589279443L;

    public enum Loss {hinge, log, squared_loss}

    private Loss m_loss = Loss.hinge;

    @Override
    protected String description() {
        return "A linear classifier trained with mini-batch stochastic gradient descent. Works best on normalised "
                + "data.";
    }

    @Override
    protected String module() {
        return "linear_model";
    }

    @Override
    protected boolean isRegressor() {
        return false;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        super.addArguments(args);
        args.add("loss", m_loss);
    }

    @OptionMetadata(displayName = "loss",
            description = "What to minimise: 'hinge' gives a linear support vector machine, 'log' logistic "
                    + "regression and 'squared_loss' linear regression.",
            commandLineParamName = "loss", commandLineParamSynopsis = "-loss <hinge|log|squared_loss>",
            displayOrder = 1)
    public Loss getLoss() {
        return m_loss;
    }

    public void setLoss(Loss loss) {
        m_loss = loss;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLMBSGDClassifier(), args);
    }
}

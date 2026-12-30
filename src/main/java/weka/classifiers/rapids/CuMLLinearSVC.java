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
 * WEKA wrapper for cuML's LinearSVC.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLLinearSVC extends AbstractCuMLLinearSVM {

    private static final long serialVersionUID = 1452827122468299L;

    public enum Loss {hinge, squared_hinge}

    private Loss m_loss = Loss.squared_hinge;
    private ClassWeight m_classWeight = ClassWeight.none;

    public CuMLLinearSVC() {
        super(Penalty.l2);
    }

    @Override
    protected String description() {
        return "Linear support vector machine for classification. Faster than SVC on large data.";
    }

    @Override
    protected String module() {
        return "svm";
    }

    @Override
    protected boolean isRegressor() {
        return false;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        super.addArguments(args);
        args.add("loss", m_loss);
        args.add("class_weight", m_classWeight);
    }

    @OptionMetadata(displayName = "loss",
            description = "The errors to minimise.",
            commandLineParamName = "loss", commandLineParamSynopsis = "-loss <hinge|squared_hinge>",
            displayOrder = 1)
    public Loss getLoss() {
        return m_loss;
    }

    public void setLoss(Loss loss) {
        m_loss = loss;
    }

    @OptionMetadata(displayName = "class_weight",
            description = "'balanced' gives rare classes more weight.",
            commandLineParamName = "class_weight", commandLineParamSynopsis = "-class_weight <none|balanced>",
            displayOrder = 20)
    public ClassWeight getClassWeight() {
        return m_classWeight;
    }

    public void setClassWeight(ClassWeight classWeight) {
        m_classWeight = classWeight;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLLinearSVC(), args);
    }
}

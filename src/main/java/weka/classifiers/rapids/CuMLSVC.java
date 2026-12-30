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
 * WEKA wrapper for cuML's SVC.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLSVC extends AbstractCuMLSVM {

    private static final long serialVersionUID = 2937016303022483L;

    public enum DecisionFunctionShape {ovo, ovr}

    private ClassWeight m_classWeight = ClassWeight.none;
    private DecisionFunctionShape m_decisionFunctionShape = DecisionFunctionShape.ovo;

    @Override
    protected String description() {
        return "Support vector machine for classification, with kernels.";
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
        args.add("class_weight", m_classWeight);
        args.add("decision_function_shape", m_decisionFunctionShape);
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

    @OptionMetadata(displayName = "decision_function_shape",
            description = "With more than two classes, train one model per pair of classes (ovo) or one per class "
                    + "(ovr).",
            commandLineParamName = "decision_function_shape",
            commandLineParamSynopsis = "-decision_function_shape <ovo|ovr>",
            displayOrder = 21)
    public DecisionFunctionShape getDecisionFunctionShape() {
        return m_decisionFunctionShape;
    }

    public void setDecisionFunctionShape(DecisionFunctionShape decisionFunctionShape) {
        m_decisionFunctionShape = decisionFunctionShape;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLSVC(), args);
    }
}

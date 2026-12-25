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
 * WEKA wrapper for cuML's RandomForestClassifier.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLRandomForestClassifier extends AbstractCuMLForest {

    private static final long serialVersionUID = 2124243541711514L;

    public enum SplitCriterion {gini, entropy}

    private SplitCriterion m_splitCriterion = SplitCriterion.gini;
    private ClassWeight m_classWeight = ClassWeight.none;

    public CuMLRandomForestClassifier() {
        super("sqrt");
    }

    @Override
    protected String description() {
        return "Random forest for classification: many decision trees that vote.";
    }

    @Override
    protected String module() {
        return "ensemble";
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
        super.addArguments(args);
        args.add("split_criterion", m_splitCriterion);
        args.add("class_weight", m_classWeight);
    }

    @OptionMetadata(displayName = "split_criterion",
            description = "How to measure the quality of a split.",
            commandLineParamName = "split_criterion",
            commandLineParamSynopsis = "-split_criterion <gini|entropy>",
            displayOrder = 1)
    public SplitCriterion getSplitCriterion() {
        return m_splitCriterion;
    }

    public void setSplitCriterion(SplitCriterion splitCriterion) {
        m_splitCriterion = splitCriterion;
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
        runClassifier(new CuMLRandomForestClassifier(), args);
    }
}

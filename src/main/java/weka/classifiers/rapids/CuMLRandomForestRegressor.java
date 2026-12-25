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
 * WEKA wrapper for cuML's RandomForestRegressor.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLRandomForestRegressor extends AbstractCuMLForest {

    private static final long serialVersionUID = 809995097978011L;

    public enum SplitCriterion {mse, poisson, gamma, inverse_gaussian}

    private SplitCriterion m_splitCriterion = SplitCriterion.mse;

    public CuMLRandomForestRegressor() {
        super("1.0");
    }

    @Override
    protected String description() {
        return "Random forest for regression: the average of many decision trees.";
    }

    @Override
    protected String module() {
        return "ensemble";
    }

    @Override
    protected boolean isRegressor() {
        return true;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        super.addArguments(args);
        args.add("split_criterion", m_splitCriterion);
    }

    @OptionMetadata(displayName = "split_criterion",
            description = "How to measure the quality of a split.",
            commandLineParamName = "split_criterion",
            commandLineParamSynopsis = "-split_criterion <mse|poisson|gamma|inverse_gaussian>",
            displayOrder = 1)
    public SplitCriterion getSplitCriterion() {
        return m_splitCriterion;
    }

    public void setSplitCriterion(SplitCriterion splitCriterion) {
        m_splitCriterion = splitCriterion;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLRandomForestRegressor(), args);
    }
}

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
 * WEKA wrapper for cuML's LogisticRegression.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLLogisticRegression extends AbstractCuMLDaskClassifier {

    private static final long serialVersionUID = 966056452160669L;

    public enum Penalty {none, l1, l2, elasticnet}

    private Penalty m_penalty = Penalty.l2;
    private double m_c = 1.0;
    private double m_l1Ratio = 0.5;
    private boolean m_fitIntercept = true;
    private ClassWeight m_classWeight = ClassWeight.none;
    private int m_maxIter = 1000;
    private double m_tol = 1e-4;
    private int m_linesearchMaxIter = 50;
    private int m_lbfgsMemory = 5;
    private boolean m_penaltyNormalized = true;

    @Override
    protected String description() {
        return "Logistic regression: a linear model for predicting classes. With Dask it predicts only the class, "
                + "without probabilities.";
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
    protected boolean producesProbabilities() {
        return !getUseDask();
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("penalty", m_penalty);
        args.add("C", m_c);
        if (m_penalty == Penalty.elasticnet) {
            args.add("l1_ratio", m_l1Ratio);
        }
        args.add("fit_intercept", m_fitIntercept);
        if (args.singleGpuOnly("class_weight", m_classWeight, ClassWeight.none)) {
            args.add("class_weight", m_classWeight);
        }
        args.add("max_iter", m_maxIter);
        args.add("tol", m_tol);
        args.add("linesearch_max_iter", m_linesearchMaxIter);
        args.add("lbfgs_memory", m_lbfgsMemory);
        args.add("penalty_normalized", m_penaltyNormalized);
    }

    @OptionMetadata(displayName = "penalty",
            description = "The kind of regularisation.",
            commandLineParamName = "penalty", commandLineParamSynopsis = "-penalty <none|l1|l2|elasticnet>",
            displayOrder = 1)
    public Penalty getPenalty() {
        return m_penalty;
    }

    public void setPenalty(Penalty penalty) {
        m_penalty = penalty;
    }

    @OptionMetadata(displayName = "C",
            description = "Inverse of the regularisation strength. Smaller values give simpler models.",
            commandLineParamName = "C", commandLineParamSynopsis = "-C <number>",
            displayOrder = 2)
    public double getC() {
        return m_c;
    }

    public void setC(double c) {
        m_c = c;
    }

    @OptionMetadata(displayName = "l1_ratio",
            description = "For the penalty 'elasticnet', the mix of the penalties: 1 is only L1 and 0 is only L2.",
            commandLineParamName = "l1_ratio", commandLineParamSynopsis = "-l1_ratio <number>",
            displayOrder = 3)
    public double getL1Ratio() {
        return m_l1Ratio;
    }

    public void setL1Ratio(double l1Ratio) {
        m_l1Ratio = l1Ratio;
    }

    @OptionMetadata(displayName = "fit_intercept",
            description = "Fit an intercept. Turn off only if the data is centered already.",
            commandLineParamName = "fit_intercept", commandLineParamSynopsis = "-fit_intercept <true|false>",
            displayOrder = 4)
    public boolean getFitIntercept() {
        return m_fitIntercept;
    }

    public void setFitIntercept(boolean fitIntercept) {
        m_fitIntercept = fitIntercept;
    }

    @OptionMetadata(displayName = "class_weight",
            description = "'balanced' gives rare classes more weight.",
            commandLineParamName = "class_weight", commandLineParamSynopsis = "-class_weight <none|balanced>",
            displayOrder = 5)
    public ClassWeight getClassWeight() {
        return m_classWeight;
    }

    public void setClassWeight(ClassWeight classWeight) {
        m_classWeight = classWeight;
    }

    @OptionMetadata(displayName = "max_iter",
            description = "Maximum number of iterations.",
            commandLineParamName = "max_iter", commandLineParamSynopsis = "-max_iter <whole number>",
            displayOrder = 6)
    public int getMaxIter() {
        return m_maxIter;
    }

    public void setMaxIter(int maxIter) {
        m_maxIter = maxIter;
    }

    @OptionMetadata(displayName = "tol",
            description = "Stop when an iteration improves the model by less than this.",
            commandLineParamName = "tol", commandLineParamSynopsis = "-tol <number>",
            displayOrder = 7)
    public double getTol() {
        return m_tol;
    }

    public void setTol(double tol) {
        m_tol = tol;
    }

    @OptionMetadata(displayName = "linesearch_max_iter",
            description = "Maximum number of line search steps in each iteration.",
            commandLineParamName = "linesearch_max_iter",
            commandLineParamSynopsis = "-linesearch_max_iter <whole number>",
            displayOrder = 8)
    public int getLinesearchMaxIter() {
        return m_linesearchMaxIter;
    }

    public void setLinesearchMaxIter(int linesearchMaxIter) {
        m_linesearchMaxIter = linesearchMaxIter;
    }

    @OptionMetadata(displayName = "lbfgs_memory",
            description = "Number of past steps the solver uses to approximate the curvature.",
            commandLineParamName = "lbfgs_memory", commandLineParamSynopsis = "-lbfgs_memory <whole number>",
            displayOrder = 9)
    public int getLbfgsMemory() {
        return m_lbfgsMemory;
    }

    public void setLbfgsMemory(int lbfgsMemory) {
        m_lbfgsMemory = lbfgsMemory;
    }

    @OptionMetadata(displayName = "penalty_normalized",
            description = "Divide the penalty by the number of instances.",
            commandLineParamName = "penalty_normalized",
            commandLineParamSynopsis = "-penalty_normalized <true|false>",
            displayOrder = 10)
    public boolean getPenaltyNormalized() {
        return m_penaltyNormalized;
    }

    public void setPenaltyNormalized(boolean penaltyNormalized) {
        m_penaltyNormalized = penaltyNormalized;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLLogisticRegression(), args);
    }
}

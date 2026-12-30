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
 * Settings that the two linear support vector machines have in common.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLLinearSVM extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 4023956178832328L;

    public enum Penalty {l1, l2}

    private Penalty m_penalty;
    private double m_c = 1.0;
    private boolean m_fitIntercept = true;
    private boolean m_penalizedIntercept = false;
    private int m_maxIter = 1000;
    private double m_tol = 1e-4;
    private int m_linesearchMaxIter = 100;
    private int m_lbfgsMemory = 5;

    /**
     * @param penalty the default for penalty, which differs between the two learners
     */
    protected AbstractCuMLLinearSVM(Penalty penalty) {
        m_penalty = penalty;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("penalty", m_penalty);
        args.add("C", m_c);
        args.add("fit_intercept", m_fitIntercept);
        args.add("penalized_intercept", m_penalizedIntercept);
        args.add("max_iter", m_maxIter);
        args.add("tol", m_tol);
        args.add("linesearch_max_iter", m_linesearchMaxIter);
        args.add("lbfgs_memory", m_lbfgsMemory);
    }

    @OptionMetadata(displayName = "penalty",
            description = "The kind of regularisation.",
            commandLineParamName = "penalty", commandLineParamSynopsis = "-penalty <l1|l2>",
            displayOrder = 2)
    public Penalty getPenalty() {
        return m_penalty;
    }

    public void setPenalty(Penalty penalty) {
        m_penalty = penalty;
    }

    @OptionMetadata(displayName = "C",
            description = "Inverse of the regularisation strength. Smaller values give simpler models.",
            commandLineParamName = "C", commandLineParamSynopsis = "-C <number>",
            displayOrder = 3)
    public double getC() {
        return m_c;
    }

    public void setC(double c) {
        m_c = c;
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

    @OptionMetadata(displayName = "penalized_intercept",
            description = "Apply the regularisation to the intercept, too.",
            commandLineParamName = "penalized_intercept",
            commandLineParamSynopsis = "-penalized_intercept <true|false>",
            displayOrder = 5)
    public boolean getPenalizedIntercept() {
        return m_penalizedIntercept;
    }

    public void setPenalizedIntercept(boolean penalizedIntercept) {
        m_penalizedIntercept = penalizedIntercept;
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
}

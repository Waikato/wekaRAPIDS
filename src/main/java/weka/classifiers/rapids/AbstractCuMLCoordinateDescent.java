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
 * Settings that Lasso and ElasticNet have in common.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLCoordinateDescent extends AbstractCuMLDaskClassifier {

    private static final long serialVersionUID = 3741217685619393L;

    public enum Solver {auto, cd, qn}

    public enum Selection {cyclic, random}

    private double m_alpha = 1.0;
    private boolean m_fitIntercept = true;
    private int m_maxIter = 1000;
    private double m_tol = 1e-3;
    private Solver m_solver = Solver.auto;
    private Selection m_selection = Selection.cyclic;

    @Override
    protected boolean isRegressor() {
        return true;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("alpha", m_alpha);
        args.add("fit_intercept", m_fitIntercept);
        args.add("max_iter", m_maxIter);
        args.add("tol", m_tol);
        if (args.singleGpuOnly("solver", m_solver, Solver.auto, Solver.cd)) {
            args.add("solver", m_solver);
        }
        args.add("selection", m_selection);
    }

    @OptionMetadata(displayName = "alpha",
            description = "Strength of the regularisation. Larger values give simpler models.",
            commandLineParamName = "alpha", commandLineParamSynopsis = "-alpha <number>",
            displayOrder = 1)
    public double getAlpha() {
        return m_alpha;
    }

    public void setAlpha(double alpha) {
        m_alpha = alpha;
    }

    @OptionMetadata(displayName = "fit_intercept",
            description = "Fit an intercept. Turn off only if the data is centered already.",
            commandLineParamName = "fit_intercept", commandLineParamSynopsis = "-fit_intercept <true|false>",
            displayOrder = 2)
    public boolean getFitIntercept() {
        return m_fitIntercept;
    }

    public void setFitIntercept(boolean fitIntercept) {
        m_fitIntercept = fitIntercept;
    }

    @OptionMetadata(displayName = "max_iter",
            description = "Maximum number of iterations.",
            commandLineParamName = "max_iter", commandLineParamSynopsis = "-max_iter <whole number>",
            displayOrder = 3)
    public int getMaxIter() {
        return m_maxIter;
    }

    public void setMaxIter(int maxIter) {
        m_maxIter = maxIter;
    }

    @OptionMetadata(displayName = "tol",
            description = "Stop when an iteration improves the model by less than this.",
            commandLineParamName = "tol", commandLineParamSynopsis = "-tol <number>",
            displayOrder = 4)
    public double getTol() {
        return m_tol;
    }

    public void setTol(double tol) {
        m_tol = tol;
    }

    @OptionMetadata(displayName = "solver",
            description = "'cd' is coordinate descent and 'qn' a quasi-Newton method, which can be faster with "
                    + "few attributes.",
            commandLineParamName = "solver", commandLineParamSynopsis = "-solver <auto|cd|qn>",
            displayOrder = 5)
    public Solver getSolver() {
        return m_solver;
    }

    public void setSolver(Solver solver) {
        m_solver = solver;
    }

    @OptionMetadata(displayName = "selection",
            description = "The order in which coordinate descent updates the coefficients. 'random' often "
                    + "converges faster.",
            commandLineParamName = "selection", commandLineParamSynopsis = "-selection <cyclic|random>",
            displayOrder = 6)
    public Selection getSelection() {
        return m_selection;
    }

    public void setSelection(Selection selection) {
        m_selection = selection;
    }
}

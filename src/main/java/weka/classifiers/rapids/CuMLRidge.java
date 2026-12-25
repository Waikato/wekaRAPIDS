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
 * WEKA wrapper for cuML's Ridge.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLRidge extends AbstractCuMLDaskClassifier {

    private static final long serialVersionUID = 3836179027502564L;

    public enum Solver {auto, eig, svd, cholesky, lsmr}

    private double m_alpha = 1.0;
    private boolean m_fitIntercept = true;
    private Solver m_solver = Solver.auto;
    private double m_tol = 1e-4;
    private int m_maxIter = 0;

    @Override
    protected String description() {
        return "Ridge regression: linear regression with an L2 penalty, which shrinks the coefficients.";
    }

    @Override
    protected String module() {
        return "linear_model";
    }

    @Override
    protected boolean isRegressor() {
        return true;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("alpha", m_alpha);
        args.add("fit_intercept", m_fitIntercept);
        if (args.singleGpuOnly("solver", m_solver, Solver.auto, Solver.eig)) {
            args.add("solver", m_solver);
        }
        args.add("tol", m_tol);
        args.addUnlessZero("max_iter", m_maxIter);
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

    @OptionMetadata(displayName = "solver",
            description = "The algorithm for solving the problem.",
            commandLineParamName = "solver", commandLineParamSynopsis = "-solver <auto|eig|svd|cholesky|lsmr>",
            displayOrder = 3)
    public Solver getSolver() {
        return m_solver;
    }

    public void setSolver(Solver solver) {
        m_solver = solver;
    }

    @OptionMetadata(displayName = "tol",
            description = "Tolerance of the lsmr solver. Other solvers ignore it.",
            commandLineParamName = "tol", commandLineParamSynopsis = "-tol <number>",
            displayOrder = 4)
    public double getTol() {
        return m_tol;
    }

    public void setTol(double tol) {
        m_tol = tol;
    }

    @OptionMetadata(displayName = "max_iter",
            description = "Maximum number of iterations of the lsmr solver. 0 means no limit. Other solvers "
                    + "ignore it.",
            commandLineParamName = "max_iter", commandLineParamSynopsis = "-max_iter <whole number>",
            displayOrder = 5)
    public int getMaxIter() {
        return m_maxIter;
    }

    public void setMaxIter(int maxIter) {
        m_maxIter = maxIter;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLRidge(), args);
    }
}

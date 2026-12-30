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
 * Settings that the two support vector machines with kernels have in common.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLSVM extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 3914754461228158L;

    public enum Kernel {rbf, linear, poly, sigmoid}

    private double m_c = 1.0;
    private Kernel m_kernel = Kernel.rbf;
    private String m_gamma = "scale";
    private int m_degree = 3;
    private double m_coef0 = 0;
    private double m_tol = 1e-3;
    private int m_maxIter = -1;
    private int m_noChangeSteps = 1000;
    private double m_cacheSize = 1024;

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("C", m_c);
        args.add("kernel", m_kernel);
        args.addNumberOrName("gamma", m_gamma, "scale", "auto");
        args.add("degree", m_degree);
        args.add("coef0", m_coef0);
        args.add("tol", m_tol);
        args.add("max_iter", m_maxIter);
        args.add("nochange_steps", m_noChangeSteps);
        args.add("cache_size", m_cacheSize);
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

    @OptionMetadata(displayName = "kernel",
            description = "The kernel function.",
            commandLineParamName = "kernel", commandLineParamSynopsis = "-kernel <rbf|linear|poly|sigmoid>",
            displayOrder = 3)
    public Kernel getKernel() {
        return m_kernel;
    }

    public void setKernel(Kernel kernel) {
        m_kernel = kernel;
    }

    @OptionMetadata(displayName = "gamma",
            description = "Scale of the rbf, poly and sigmoid kernels: 'scale', 'auto' or a number.",
            commandLineParamName = "gamma", commandLineParamSynopsis = "-gamma <name or number>",
            displayOrder = 4)
    public String getGamma() {
        return m_gamma;
    }

    public void setGamma(String gamma) {
        m_gamma = gamma;
    }

    @OptionMetadata(displayName = "degree",
            description = "Degree of the poly kernel.",
            commandLineParamName = "degree", commandLineParamSynopsis = "-degree <whole number>",
            displayOrder = 5)
    public int getDegree() {
        return m_degree;
    }

    public void setDegree(int degree) {
        m_degree = degree;
    }

    @OptionMetadata(displayName = "coef0",
            description = "Constant term of the poly and sigmoid kernels.",
            commandLineParamName = "coef0", commandLineParamSynopsis = "-coef0 <number>",
            displayOrder = 6)
    public double getCoef0() {
        return m_coef0;
    }

    public void setCoef0(double coef0) {
        m_coef0 = coef0;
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

    @OptionMetadata(displayName = "max_iter",
            description = "Maximum number of iterations. -1 means no limit.",
            commandLineParamName = "max_iter", commandLineParamSynopsis = "-max_iter <whole number>",
            displayOrder = 8)
    public int getMaxIter() {
        return m_maxIter;
    }

    public void setMaxIter(int maxIter) {
        m_maxIter = maxIter;
    }

    @OptionMetadata(displayName = "nochange_steps",
            description = "Stop after this many steps without progress.",
            commandLineParamName = "nochange_steps", commandLineParamSynopsis = "-nochange_steps <whole number>",
            displayOrder = 9)
    public int getNoChangeSteps() {
        return m_noChangeSteps;
    }

    public void setNoChangeSteps(int noChangeSteps) {
        m_noChangeSteps = noChangeSteps;
    }

    @OptionMetadata(displayName = "cache_size",
            description = "Memory for kernel values during training, in MiB. More is faster.",
            commandLineParamName = "cache_size", commandLineParamSynopsis = "-cache_size <number>",
            displayOrder = 10)
    public double getCacheSize() {
        return m_cacheSize;
    }

    public void setCacheSize(double cacheSize) {
        m_cacheSize = cacheSize;
    }
}

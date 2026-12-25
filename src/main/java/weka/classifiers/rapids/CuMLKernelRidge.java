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
 * WEKA wrapper for cuML's KernelRidge.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLKernelRidge extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 2386389783147879L;

    public enum Kernel {linear, rbf, poly, sigmoid, laplacian, cosine, chi2, additive_chi2}

    private double m_alpha = 1.0;
    private Kernel m_kernel = Kernel.linear;
    private double m_gamma = 0;
    private double m_degree = 3;
    private double m_coef0 = 1;

    @Override
    protected String description() {
        return "Kernel ridge regression: ridge regression with a kernel, which can fit curves. Memory use grows "
                + "with the square of the number of instances.";
    }

    @Override
    protected String module() {
        return "kernel_ridge";
    }

    @Override
    protected boolean isRegressor() {
        return true;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("alpha", m_alpha);
        args.add("kernel", m_kernel);
        // chi2 is the only kernel for which cuML has no default
        args.addUnlessZero("gamma", m_gamma == 0 && m_kernel == Kernel.chi2 ? 1 : m_gamma);
        args.add("degree", m_degree);
        args.add("coef0", m_coef0);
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

    @OptionMetadata(displayName = "kernel",
            description = "The kernel function. The two chi2 kernels need data without negative values.",
            commandLineParamName = "kernel",
            commandLineParamSynopsis = "-kernel <linear|rbf|poly|sigmoid|laplacian|cosine|chi2|additive_chi2>",
            displayOrder = 2)
    public Kernel getKernel() {
        return m_kernel;
    }

    public void setKernel(Kernel kernel) {
        m_kernel = kernel;
    }

    @OptionMetadata(displayName = "gamma",
            description = "Scale of the rbf, laplacian, poly, sigmoid and chi2 kernels. 0 means the default of "
                    + "the kernel.",
            commandLineParamName = "gamma", commandLineParamSynopsis = "-gamma <number>",
            displayOrder = 3)
    public double getGamma() {
        return m_gamma;
    }

    public void setGamma(double gamma) {
        m_gamma = gamma;
    }

    @OptionMetadata(displayName = "degree",
            description = "Degree of the poly kernel.",
            commandLineParamName = "degree", commandLineParamSynopsis = "-degree <number>",
            displayOrder = 4)
    public double getDegree() {
        return m_degree;
    }

    public void setDegree(double degree) {
        m_degree = degree;
    }

    @OptionMetadata(displayName = "coef0",
            description = "Constant term of the poly and sigmoid kernels.",
            commandLineParamName = "coef0", commandLineParamSynopsis = "-coef0 <number>",
            displayOrder = 5)
    public double getCoef0() {
        return m_coef0;
    }

    public void setCoef0(double coef0) {
        m_coef0 = coef0;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLKernelRidge(), args);
    }
}

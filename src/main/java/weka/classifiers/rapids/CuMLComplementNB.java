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
 * WEKA wrapper for cuML's ComplementNB.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLComplementNB extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 2593314898921364L;

    private double m_alpha = 1.0;
    private boolean m_fitPrior = true;
    private boolean m_norm = false;

    @Override
    protected String description() {
        return "Complement naive Bayes: a variant of multinomial naive Bayes for classes of very different sizes. "
                + "Doesn't accept negative values.";
    }

    @Override
    protected String module() {
        return "naive_bayes";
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
        args.add("alpha", m_alpha);
        args.add("fit_prior", m_fitPrior);
        args.add("norm", m_norm);
    }

    @OptionMetadata(displayName = "alpha",
            description = "Additive (Laplace) smoothing. 0 means no smoothing.",
            commandLineParamName = "alpha", commandLineParamSynopsis = "-alpha <number>",
            displayOrder = 1)
    public double getAlpha() {
        return m_alpha;
    }

    public void setAlpha(double alpha) {
        m_alpha = alpha;
    }

    @OptionMetadata(displayName = "fit_prior",
            description = "Learn how frequent the classes are. If false, all classes are equally likely "
                    + "beforehand.",
            commandLineParamName = "fit_prior", commandLineParamSynopsis = "-fit_prior <true|false>",
            displayOrder = 2)
    public boolean getFitPrior() {
        return m_fitPrior;
    }

    public void setFitPrior(boolean fitPrior) {
        m_fitPrior = fitPrior;
    }

    @OptionMetadata(displayName = "norm",
            description = "Normalise the weights a second time.",
            commandLineParamName = "norm", commandLineParamSynopsis = "-norm <true|false>",
            displayOrder = 3)
    public boolean getNorm() {
        return m_norm;
    }

    public void setNorm(boolean norm) {
        m_norm = norm;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLComplementNB(), args);
    }
}

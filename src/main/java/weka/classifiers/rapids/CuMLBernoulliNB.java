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
 * WEKA wrapper for cuML's BernoulliNB.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLBernoulliNB extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 3045217901626305L;

    private double m_alpha = 1.0;
    private double m_binarize = 0;
    private boolean m_fitPrior = true;

    @Override
    protected String description() {
        return "Bernoulli naive Bayes, for attributes that are either on or off.";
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
        args.add("binarize", m_binarize);
        args.add("fit_prior", m_fitPrior);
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

    @OptionMetadata(displayName = "binarize",
            description = "Attribute values above this count as on.",
            commandLineParamName = "binarize", commandLineParamSynopsis = "-binarize <number>",
            displayOrder = 2)
    public double getBinarize() {
        return m_binarize;
    }

    public void setBinarize(double binarize) {
        m_binarize = binarize;
    }

    @OptionMetadata(displayName = "fit_prior",
            description = "Learn how frequent the classes are. If false, all classes are equally likely "
                    + "beforehand.",
            commandLineParamName = "fit_prior", commandLineParamSynopsis = "-fit_prior <true|false>",
            displayOrder = 3)
    public boolean getFitPrior() {
        return m_fitPrior;
    }

    public void setFitPrior(boolean fitPrior) {
        m_fitPrior = fitPrior;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLBernoulliNB(), args);
    }
}

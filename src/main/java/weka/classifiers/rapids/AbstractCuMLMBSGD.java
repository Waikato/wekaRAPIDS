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
 * Settings that the two learners using mini-batch stochastic gradient descent
 * have in common.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLMBSGD extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 2032406835202221L;

    public enum Penalty {none, l1, l2, elasticnet}

    public enum LearningRate {constant, invscaling, adaptive}

    private Penalty m_penalty = Penalty.l2;
    private double m_alpha = 1e-4;
    private double m_l1Ratio = 0.15;
    private boolean m_fitIntercept = true;
    private int m_epochs = 1000;
    private int m_miniBatchSize = 32;
    private LearningRate m_learningRate = LearningRate.constant;
    private double m_eta0 = 0.001;
    private double m_powerT = 0.5;
    private double m_tol = 1e-3;
    private int m_numIterNoChange = 5;
    private boolean m_shuffle = true;

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("penalty", m_penalty);
        args.add("alpha", m_alpha);
        args.add("l1_ratio", m_l1Ratio);
        args.add("fit_intercept", m_fitIntercept);
        args.add("epochs", m_epochs);
        args.add("batch_size", m_miniBatchSize);
        args.add("learning_rate", m_learningRate);
        args.add("eta0", m_eta0);
        args.add("power_t", m_powerT);
        args.add("tol", m_tol);
        args.add("n_iter_no_change", m_numIterNoChange);
        args.add("shuffle", m_shuffle);
    }

    @OptionMetadata(displayName = "penalty",
            description = "The kind of regularisation.",
            commandLineParamName = "penalty", commandLineParamSynopsis = "-penalty <none|l1|l2|elasticnet>",
            displayOrder = 2)
    public Penalty getPenalty() {
        return m_penalty;
    }

    public void setPenalty(Penalty penalty) {
        m_penalty = penalty;
    }

    @OptionMetadata(displayName = "alpha",
            description = "Strength of the regularisation. Larger values give simpler models.",
            commandLineParamName = "alpha", commandLineParamSynopsis = "-alpha <number>",
            displayOrder = 3)
    public double getAlpha() {
        return m_alpha;
    }

    public void setAlpha(double alpha) {
        m_alpha = alpha;
    }

    @OptionMetadata(displayName = "l1_ratio",
            description = "For the penalty 'elasticnet', the mix of the penalties: 1 is only L1 and 0 is only L2.",
            commandLineParamName = "l1_ratio", commandLineParamSynopsis = "-l1_ratio <number>",
            displayOrder = 4)
    public double getL1Ratio() {
        return m_l1Ratio;
    }

    public void setL1Ratio(double l1Ratio) {
        m_l1Ratio = l1Ratio;
    }

    @OptionMetadata(displayName = "fit_intercept",
            description = "Fit an intercept. Turn off only if the data is centered already.",
            commandLineParamName = "fit_intercept", commandLineParamSynopsis = "-fit_intercept <true|false>",
            displayOrder = 5)
    public boolean getFitIntercept() {
        return m_fitIntercept;
    }

    public void setFitIntercept(boolean fitIntercept) {
        m_fitIntercept = fitIntercept;
    }

    @OptionMetadata(displayName = "epochs",
            description = "Maximum number of passes over the training data.",
            commandLineParamName = "epochs", commandLineParamSynopsis = "-epochs <whole number>",
            displayOrder = 6)
    public int getEpochs() {
        return m_epochs;
    }

    public void setEpochs(int epochs) {
        m_epochs = epochs;
    }

    @OptionMetadata(displayName = "batch_size (training)",
            description = "Number of instances in each training step.",
            commandLineParamName = "mini_batch_size",
            commandLineParamSynopsis = "-mini_batch_size <whole number>",
            displayOrder = 7)
    public int getMiniBatchSize() {
        return m_miniBatchSize;
    }

    public void setMiniBatchSize(int miniBatchSize) {
        m_miniBatchSize = miniBatchSize;
    }

    @OptionMetadata(displayName = "learning_rate",
            description = "How the step size changes: 'constant' keeps eta0, 'invscaling' lowers it steadily, and "
                    + "'adaptive' lowers it when training stops improving.",
            commandLineParamName = "learning_rate",
            commandLineParamSynopsis = "-learning_rate <constant|invscaling|adaptive>",
            displayOrder = 8)
    public LearningRate getLearningRate() {
        return m_learningRate;
    }

    public void setLearningRate(LearningRate learningRate) {
        m_learningRate = learningRate;
    }

    @OptionMetadata(displayName = "eta0",
            description = "Initial step size.",
            commandLineParamName = "eta0", commandLineParamSynopsis = "-eta0 <number>",
            displayOrder = 9)
    public double getEta0() {
        return m_eta0;
    }

    public void setEta0(double eta0) {
        m_eta0 = eta0;
    }

    @OptionMetadata(displayName = "power_t",
            description = "Exponent for the learning rate 'invscaling'.",
            commandLineParamName = "power_t", commandLineParamSynopsis = "-power_t <number>",
            displayOrder = 10)
    public double getPowerT() {
        return m_powerT;
    }

    public void setPowerT(double powerT) {
        m_powerT = powerT;
    }

    @OptionMetadata(displayName = "tol",
            description = "Stop when an iteration improves the model by less than this.",
            commandLineParamName = "tol", commandLineParamSynopsis = "-tol <number>",
            displayOrder = 11)
    public double getTol() {
        return m_tol;
    }

    public void setTol(double tol) {
        m_tol = tol;
    }

    @OptionMetadata(displayName = "n_iter_no_change",
            description = "Stop after this many epochs without improvement.",
            commandLineParamName = "n_iter_no_change",
            commandLineParamSynopsis = "-n_iter_no_change <whole number>",
            displayOrder = 12)
    public int getNumIterNoChange() {
        return m_numIterNoChange;
    }

    public void setNumIterNoChange(int numIterNoChange) {
        m_numIterNoChange = numIterNoChange;
    }

    @OptionMetadata(displayName = "shuffle",
            description = "Shuffle the training data after each epoch.",
            commandLineParamName = "shuffle", commandLineParamSynopsis = "-shuffle <true|false>",
            displayOrder = 13)
    public boolean getShuffle() {
        return m_shuffle;
    }

    public void setShuffle(boolean shuffle) {
        m_shuffle = shuffle;
    }
}

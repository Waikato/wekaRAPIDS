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
import weka.core.Randomizable;
import weka.core.WekaException;

/**
 * Settings that the two random forests have in common.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLForest extends AbstractCuMLDaskClassifier implements Randomizable {

    private static final long serialVersionUID = 3329867703573149L;

    private int m_numEstimators = 100;
    private int m_maxDepth = 0;
    private int m_maxLeafNodes = 0;
    private String m_maxFeatures;
    private int m_minSamplesLeaf = 1;
    private int m_minSamplesSplit = 2;
    private double m_minImpurityDecrease = 0;
    private boolean m_bootstrap = true;
    private double m_maxSamples = 1.0;
    private int m_numBins = 128;
    private int m_seed = 1;
    private int m_maxBatchSize = 4096;
    private int m_numStreams = 4;

    /**
     * @param maxFeatures the default for max_features, which differs between the two learners
     */
    protected AbstractCuMLForest(String maxFeatures) {
        m_maxFeatures = maxFeatures;
    }

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("n_estimators", m_numEstimators);
        args.addUnlessZero("max_depth", m_maxDepth);
        args.addUnlessZero("max_leaf_nodes", m_maxLeafNodes);
        args.addNumberOrName("max_features", m_maxFeatures, "sqrt", "log2");
        args.add("min_samples_leaf", m_minSamplesLeaf);
        args.add("min_samples_split", m_minSamplesSplit);
        args.add("min_impurity_decrease", m_minImpurityDecrease);
        args.add("bootstrap", m_bootstrap);
        args.add("max_samples", m_maxSamples);
        args.add("n_bins", m_numBins);
        args.add("random_state", m_seed);
        args.add("max_batch_size", m_maxBatchSize);
        if (args.singleGpuOnly("n_streams", m_numStreams, 4)) {
            args.add("n_streams", m_numStreams);
        }
    }

    @OptionMetadata(displayName = "n_estimators",
            description = "Number of trees.",
            commandLineParamName = "n_estimators", commandLineParamSynopsis = "-n_estimators <whole number>",
            displayOrder = 2)
    public int getNumEstimators() {
        return m_numEstimators;
    }

    public void setNumEstimators(int numEstimators) {
        m_numEstimators = numEstimators;
    }

    @OptionMetadata(displayName = "max_depth",
            description = "Maximum depth of the trees. 0 means no limit.",
            commandLineParamName = "max_depth", commandLineParamSynopsis = "-max_depth <whole number>",
            displayOrder = 3)
    public int getMaxDepth() {
        return m_maxDepth;
    }

    public void setMaxDepth(int maxDepth) {
        m_maxDepth = maxDepth;
    }

    @OptionMetadata(displayName = "max_leaf_nodes",
            description = "Maximum number of leaves in each tree. 0 means no limit.",
            commandLineParamName = "max_leaf_nodes", commandLineParamSynopsis = "-max_leaf_nodes <whole number>",
            displayOrder = 4)
    public int getMaxLeafNodes() {
        return m_maxLeafNodes;
    }

    public void setMaxLeafNodes(int maxLeafNodes) {
        m_maxLeafNodes = maxLeafNodes;
    }

    @OptionMetadata(displayName = "max_features",
            description = "Attributes to consider for each split: 'sqrt', 'log2', a whole number of attributes, "
                    + "or a fraction such as 0.5. 1.0 means all of them.",
            commandLineParamName = "max_features", commandLineParamSynopsis = "-max_features <name or number>",
            displayOrder = 5)
    public String getMaxFeatures() {
        return m_maxFeatures;
    }

    public void setMaxFeatures(String maxFeatures) {
        m_maxFeatures = maxFeatures;
    }

    @OptionMetadata(displayName = "min_samples_leaf",
            description = "Minimum number of instances in each leaf.",
            commandLineParamName = "min_samples_leaf",
            commandLineParamSynopsis = "-min_samples_leaf <whole number>",
            displayOrder = 6)
    public int getMinSamplesLeaf() {
        return m_minSamplesLeaf;
    }

    public void setMinSamplesLeaf(int minSamplesLeaf) {
        m_minSamplesLeaf = minSamplesLeaf;
    }

    @OptionMetadata(displayName = "min_samples_split",
            description = "Minimum number of instances for splitting a node.",
            commandLineParamName = "min_samples_split",
            commandLineParamSynopsis = "-min_samples_split <whole number>",
            displayOrder = 7)
    public int getMinSamplesSplit() {
        return m_minSamplesSplit;
    }

    public void setMinSamplesSplit(int minSamplesSplit) {
        m_minSamplesSplit = minSamplesSplit;
    }

    @OptionMetadata(displayName = "min_impurity_decrease",
            description = "Split a node only if that improves it by more than this.",
            commandLineParamName = "min_impurity_decrease",
            commandLineParamSynopsis = "-min_impurity_decrease <number>",
            displayOrder = 8)
    public double getMinImpurityDecrease() {
        return m_minImpurityDecrease;
    }

    public void setMinImpurityDecrease(double minImpurityDecrease) {
        m_minImpurityDecrease = minImpurityDecrease;
    }

    @OptionMetadata(displayName = "bootstrap",
            description = "Train each tree on a random sample of the data, drawn with replacement.",
            commandLineParamName = "bootstrap", commandLineParamSynopsis = "-bootstrap <true|false>",
            displayOrder = 9)
    public boolean getBootstrap() {
        return m_bootstrap;
    }

    public void setBootstrap(boolean bootstrap) {
        m_bootstrap = bootstrap;
    }

    @OptionMetadata(displayName = "max_samples",
            description = "Size of the sample for each tree, as a fraction of the training data.",
            commandLineParamName = "max_samples", commandLineParamSynopsis = "-max_samples <number>",
            displayOrder = 10)
    public double getMaxSamples() {
        return m_maxSamples;
    }

    public void setMaxSamples(double maxSamples) {
        m_maxSamples = maxSamples;
    }

    @OptionMetadata(displayName = "n_bins",
            description = "Maximum number of split points to consider for each attribute.",
            commandLineParamName = "n_bins", commandLineParamSynopsis = "-n_bins <whole number>",
            displayOrder = 11)
    public int getNumBins() {
        return m_numBins;
    }

    public void setNumBins(int numBins) {
        m_numBins = numBins;
    }

    @OptionMetadata(displayName = "random_state",
            description = "Seed for random numbers. The same seed gives the same forest.",
            commandLineParamName = "random_state", commandLineParamSynopsis = "-random_state <whole number>",
            displayOrder = 12)
    @Override
    public int getSeed() {
        return m_seed;
    }

    @Override
    public void setSeed(int seed) {
        m_seed = seed;
    }

    @OptionMetadata(displayName = "max_batch_size",
            description = "Maximum number of nodes to process at the same time. Affects only speed and memory.",
            commandLineParamName = "max_batch_size", commandLineParamSynopsis = "-max_batch_size <whole number>",
            displayOrder = 13)
    public int getMaxBatchSize() {
        return m_maxBatchSize;
    }

    public void setMaxBatchSize(int maxBatchSize) {
        m_maxBatchSize = maxBatchSize;
    }

    @OptionMetadata(displayName = "n_streams",
            description = "Number of trees to build at the same time. Affects only speed and memory.",
            commandLineParamName = "n_streams", commandLineParamSynopsis = "-n_streams <whole number>",
            displayOrder = 14)
    public int getNumStreams() {
        return m_numStreams;
    }

    public void setNumStreams(int numStreams) {
        m_numStreams = numStreams;
    }
}

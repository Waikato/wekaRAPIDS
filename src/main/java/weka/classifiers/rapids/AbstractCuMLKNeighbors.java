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
 * Settings that the two nearest neighbour learners have in common.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLKNeighbors extends AbstractCuMLDaskClassifier {

    private static final long serialVersionUID = 60418229254151L;

    public enum Weights {uniform, distance}

    public enum Metric {euclidean, manhattan, chebyshev, minkowski, cosine, correlation, canberra}

    private int m_numNeighbors = 5;
    private Weights m_weights = Weights.uniform;
    private Metric m_metric = Metric.euclidean;
    private double m_minkowskiP = 2;

    @Override
    protected void addArguments(CuMLArguments args) throws WekaException {
        args.add("n_neighbors", m_numNeighbors);
        if (args.singleGpuOnly("weights", m_weights, Weights.uniform)) {
            args.add("weights", m_weights);
        }
        if (args.singleGpuOnly("metric", m_metric, Metric.euclidean)) {
            args.add("metric", m_metric);
        }
        if (m_metric == Metric.minkowski) {
            args.add("p", m_minkowskiP);
        }
    }

    @OptionMetadata(displayName = "n_neighbors",
            description = "Number of neighbours to use.",
            commandLineParamName = "n_neighbors", commandLineParamSynopsis = "-n_neighbors <whole number>",
            displayOrder = 1)
    public int getNumNeighbors() {
        return m_numNeighbors;
    }

    public void setNumNeighbors(int numNeighbors) {
        m_numNeighbors = numNeighbors;
    }

    @OptionMetadata(displayName = "weights",
            description = "'distance' gives closer neighbours more weight.",
            commandLineParamName = "weights", commandLineParamSynopsis = "-weights <uniform|distance>",
            displayOrder = 2)
    public Weights getWeights() {
        return m_weights;
    }

    public void setWeights(Weights weights) {
        m_weights = weights;
    }

    @OptionMetadata(displayName = "metric",
            description = "How to measure distances.",
            commandLineParamName = "metric",
            commandLineParamSynopsis = "-metric <euclidean|manhattan|chebyshev|minkowski|cosine|correlation|canberra>",
            displayOrder = 3)
    public Metric getMetric() {
        return m_metric;
    }

    public void setMetric(Metric metric) {
        m_metric = metric;
    }

    @OptionMetadata(displayName = "p (minkowski)",
            description = "Exponent for the metric 'minkowski'.",
            commandLineParamName = "minkowski_p", commandLineParamSynopsis = "-minkowski_p <number>",
            displayOrder = 4)
    public double getMinkowskiP() {
        return m_minkowskiP;
    }

    public void setMinkowskiP(double minkowskiP) {
        m_minkowskiP = minkowskiP;
    }
}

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
 * WEKA wrapper for cuML's ElasticNet.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLElasticNet extends AbstractCuMLCoordinateDescent {

    private static final long serialVersionUID = 583470166405255L;

    private double m_l1Ratio = 0.5;

    @Override
    protected String description() {
        return "Elastic net: linear regression with a mix of the penalties of Lasso (L1) and Ridge (L2).";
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
        super.addArguments(args);
        args.add("l1_ratio", m_l1Ratio);
    }

    @OptionMetadata(displayName = "l1_ratio",
            description = "The mix of the two penalties: 1 is only L1, as in Lasso, and 0 is only L2.",
            commandLineParamName = "l1_ratio", commandLineParamSynopsis = "-l1_ratio <number>",
            displayOrder = 2)
    public double getL1Ratio() {
        return m_l1Ratio;
    }

    public void setL1Ratio(double l1Ratio) {
        m_l1Ratio = l1Ratio;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLElasticNet(), args);
    }
}

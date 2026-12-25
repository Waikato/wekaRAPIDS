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

/**
 * WEKA wrapper for cuML's MBSGDRegressor.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLMBSGDRegressor extends AbstractCuMLMBSGD {

    private static final long serialVersionUID = 3920701228068405L;

    @Override
    protected String description() {
        return "Linear regression trained with mini-batch stochastic gradient descent. Works best on normalised "
                + "data.";
    }

    @Override
    protected String module() {
        return "linear_model";
    }

    @Override
    protected boolean isRegressor() {
        return true;
    }

    public static void main(String[] args) {
        runClassifier(new CuMLMBSGDRegressor(), args);
    }
}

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

import weka.core.WekaException;

/**
 * WEKA wrapper for cuML's Lasso.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class CuMLLasso extends AbstractCuMLCoordinateDescent {

    private static final long serialVersionUID = 701618213848334L;

    @Override
    protected String description() {
        return "Lasso: linear regression with an L1 penalty, which removes unimportant attributes from the model.";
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
        if (args.isDask()) {
            // cuML's Dask version is an elastic net with another default
            args.add("l1_ratio", 1.0);
        }
    }

    public static void main(String[] args) {
        runClassifier(new CuMLLasso(), args);
    }
}

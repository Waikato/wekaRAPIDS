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
 * Base for cuML estimators that also have a Dask version, which can use several
 * GPUs.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public abstract class AbstractCuMLDaskClassifier extends AbstractCuMLClassifier {

    private static final long serialVersionUID = 5327640181216098122L;

    /**
     * Python expression for splitting a cuDF frame across the Dask workers.
     */
    private static final String PARTITIONS = "npartitions=len(dask_cluster.workers)";

    private boolean m_useDask;

    @OptionMetadata(displayName = "use Dask",
            description = "Use all GPUs of this computer through Dask. Worthwhile only with several GPUs; on one "
                    + "GPU it is slower.",
            commandLineParamName = "dask", commandLineParamSynopsis = "-dask",
            commandLineParamIsFlag = true, displayOrder = 100)
    public boolean getUseDask() {
        return m_useDask;
    }

    public void setUseDask(boolean useDask) {
        m_useDask = useDask;
    }

    /**
     * Whether to pass Dask arrays rather than Dask cuDF frames.
     */
    protected boolean needsDaskArrays() {
        return false;
    }

    @Override
    protected String trainScriptSetup(String modelVar) throws WekaException {
        if (!m_useDask) {
            return super.trainScriptSetup(modelVar);
        }
        CuMLArguments args = new CuMLArguments(true);
        addArguments(args);
        return "from cuml.dask." + module() + " import " + estimator() + "\n"
                + "import dask_cudf\n"
                + "start_dask()\n"
                + modelVar + " = " + estimator() + "(client=dask_client, " + args + ")\n"
                + distribute("X") + distribute("Y");
    }

    @Override
    protected String predictScript(String modelVar) {
        return m_useDask ? "import dask_cudf\n" + distribute("X") + super.predictScript(modelVar)
                : super.predictScript(modelVar);
    }

    private String distribute(String variable) {
        return variable + " = dask_cudf.from_cudf(" + variable + ", " + PARTITIONS + ")"
                + (needsDaskArrays() ? ".to_dask_array()" : "") + "\n";
    }
}

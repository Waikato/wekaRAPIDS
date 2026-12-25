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

package weka.python;

import org.junit.Test;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.WekaException;

import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Arrays;

import static org.junit.Assert.*;

/**
 * Tests for the parts of {@link JepRuntime} that run before Python is embedded.
 */
public class JepRuntimeOfflineTest {

    private static final String GOOD = "missing=\nprefix=/env\nexecutable=/env/bin/python\n"
            + "jep_version=" + JepRuntime.JEP_VERSION + "\njep_library=/env/jep/libjep.so\n";

    private static String problem(String output) throws WekaException {
        return JepRuntime.problem(JepRuntime.parse(output));
    }

    @Test
    public void acceptsACompleteEnvironment() throws Exception {
        assertNull(problem(GOOD));
        assertEquals("/env", JepRuntime.parse(GOOD).getProperty("prefix"));
    }

    @Test
    public void namesMissingModules() throws Exception {
        assertTrue(problem("missing=jep, cuml\nprefix=/env\n").contains("lacks: jep, cuml"));
    }

    @Test
    public void rejectsAnotherJepVersion() throws Exception {
        String message = problem(GOOD.replace(JepRuntime.JEP_VERSION, "4.2.2"));
        assertTrue(message, message.contains("4.2.2") && message.contains("jep=" + JepRuntime.JEP_VERSION));
    }

    @Test
    public void copiesInstancesIntoOneBufferPerAttribute() {
        Instances data = new Instances("d", new ArrayList<>(Arrays.asList(
                new Attribute("a"), new Attribute("c", Arrays.asList("x", "y")))), 2);
        data.add(new DenseInstance(1, new double[]{1.5, 1}));
        data.add(new DenseInstance(1, new double[]{-2, 0}));
        FloatBuffer[] columns = JepRuntime.toColumns(data);
        assertEquals(2, columns.length);
        assertTrue(columns[0].isDirect());
        assertEquals(FloatBuffer.wrap(new float[]{1.5f, -2}), columns[0]);
        assertEquals(FloatBuffer.wrap(new float[]{1, 0}), columns[1]);
    }
}

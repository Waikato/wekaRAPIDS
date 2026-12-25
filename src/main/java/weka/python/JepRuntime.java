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

import jep.DirectNDArray;
import jep.JepConfig;
import jep.JepException;
import jep.MainInterpreter;
import jep.NDArray;
import jep.PyConfig;
import jep.SharedInterpreter;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.WekaException;
import weka.core.WekaPackageManager;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.StringReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;

/**
 * Python embedded in this JVM through Jep. CPython can be started only once per
 * process and Jep interpreters are bound to the thread that created them, so
 * there is one instance, and one thread that does all Python work.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public final class JepRuntime implements PythonRuntime {

    /**
     * Must match the version of the bundled jep.jar
     */
    static final String JEP_VERSION = "4.4.0";

    private static final int SHUTDOWN_TIMEOUT_SECONDS = 10;

    /**
     * Follows messages about an environment that can't be used
     */
    static final String HELP = " See https://github.com/Waikato/wekaRAPIDS for how to set up an environment.";

    private static volatile JepRuntime s_instance;

    /**
     * Set when starting Python failed in a way that can't be retried
     */
    private static WekaException s_startFailure;

    private final String m_prefix;

    private final ExecutorService m_thread;

    private final JepSession m_session = new JepSession();

    /**
     * Only used on the Python thread
     */
    private SharedInterpreter m_py;

    /**
     * Get the Python runtime of this JVM, starting it on the first call.
     *
     * @return the runtime
     * @throws WekaException if there is no usable environment
     */
    public static synchronized JepRuntime get() throws WekaException {
        if (s_startFailure != null) {
            throw s_startFailure;
        }
        if (s_instance == null) {
            Properties env = findEnvironment("python", finder());
            String prefix = env.getProperty("prefix");
            System.err.println("wekaRAPIDS uses the Python environment " + prefix);
            try {
                s_instance = new JepRuntime(env);
            } catch (Exception | LinkageError e) {
                s_startFailure = new WekaException("Could not start Python from " + prefix
                        + ". Restart WEKA after fixing the problem.\n\n" + e.getMessage(), e);
                throw s_startFailure;
            }
        }
        return s_instance;
    }

    /**
     * @return the finder for the user's environments
     */
    static PythonFinder finder() {
        return new PythonFinder(System.getenv(PythonFinder.VARIABLE), new File(System.getProperty("user.home")),
                new File("/opt"), new File(WekaPackageManager.PROPERTIES_DIR, "wekaRAPIDS.props"));
    }

    /**
     * @return the location of the environment that is in use, or null if python
     * was not started yet
     */
    static String runningPrefix() {
        JepRuntime runtime = s_instance;
        return runtime == null ? null : runtime.m_prefix;
    }

    /**
     * Get the environment set by the environment variable or chosen in the
     * settings, or else the first usable one.
     *
     * @param pathCommand the python in the PATH, which is tried first
     * @param finder      supplies the others
     */
    static Properties findEnvironment(String pathCommand, PythonFinder finder) throws WekaException {
        if (finder.override() != null) {
            try {
                return checkEnvironment(finder.override());
            } catch (WekaException e) {
                throw new WekaException("The Python environment set by the environment variable "
                        + PythonFinder.VARIABLE + " can't be used.\n\n" + e.getMessage(), e);
            }
        }
        if (finder.chosen() != null) {
            try {
                return checkEnvironment(finder.chosen());
            } catch (WekaException e) {
                throw new WekaException("The Python environment chosen under " + PythonEnvironmentPanel.MENU
                        + " can't be used. Please choose another one there.\n\n" + e.getMessage(), e);
            }
        }
        List<String> commands = new ArrayList<>();
        commands.add(pathCommand);
        commands.addAll(finder.candidates());
        StringBuilder problems = new StringBuilder();
        for (String command : commands) {
            try {
                return checkEnvironment(command);
            } catch (WekaException e) {
                problems.append("\n\n").append(e.getMessage());
            }
        }
        throw new WekaException("Found no Python environment with RAPIDS and Jep. If you have one, choose it under "
                + PythonEnvironmentPanel.MENU + " in the WEKA GUI Chooser, or set the environment variable "
                + PythonFinder.VARIABLE + " to its bin/python. Tried:" + problems);
    }

    private static Properties checkEnvironment(String command) throws WekaException {
        Properties env = inspect(command);
        String problem = problem(env);
        if (problem != null) {
            throw new WekaException("The Python environment of '" + command + "' " + problem + HELP);
        }
        return env;
    }

    /**
     * Runs the python executable to find out where its environment is and what
     * it has.
     */
    static Properties inspect(String command) throws WekaException {
        String output;
        try {
            Process p = new ProcessBuilder(command, "-c", resource("check_env.py")).redirectErrorStream(true).start();
            p.getOutputStream().close();
            output = readAll(p.getInputStream());
            if (p.waitFor() != 0) {
                throw new WekaException("The Python command '" + command + "' failed:\n\n" + output);
            }
        } catch (IOException e) {
            throw new WekaException("Could not run the Python command '" + command + "': " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new WekaException("Interrupted while checking the Python command '" + command + "'", e);
        }
        return parse(output);
    }

    static Properties parse(String output) throws WekaException {
        Properties env = new Properties();
        try {
            env.load(new StringReader(output));
        } catch (IOException e) {
            throw new WekaException(e);
        }
        return env;
    }

    /**
     * @return what keeps us from using the environment, or null if it is fine
     */
    static String problem(Properties env) {
        String missing = env.getProperty("missing", "");
        if (!missing.isEmpty()) {
            return "lacks: " + missing + ".";
        }
        String jep = env.getProperty("jep_version");
        if (!JEP_VERSION.equals(jep)) {
            return "has Jep " + jep + ", but this version of wekaRAPIDS needs Jep " + JEP_VERSION
                    + " (conda install -c conda-forge jep=" + JEP_VERSION + ").";
        }
        return null;
    }

    private JepRuntime(Properties env) throws Exception {
        m_prefix = env.getProperty("prefix");
        m_thread = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "wekaRAPIDS-python");
            t.setDaemon(true);
            return t;
        });
        MainInterpreter.setJepLibraryPath(env.getProperty("jep_library"));
        // also makes Dask start its workers with python instead of java
        MainInterpreter.setInitParams(new PyConfig().setProgramName(env.getProperty("executable")));
        SharedInterpreter.setConfig(new JepConfig().setClassLoader(JepRuntime.class.getClassLoader()));
        String bootstrap = resource("bootstrap.py");
        await(() -> {
            m_py = new SharedInterpreter();
            m_py.exec(bootstrap);
            return null;
        });
        Runtime.getRuntime().addShutdownHook(new Thread(this::shutdown, "wekaRAPIDS-shutdown"));
    }

    @Override
    public <T> T call(Task<T> task) throws Exception {
        return await(() -> {
            try {
                return task.run(m_session);
            } finally {
                m_py.exec("X = Y = preds = None");
            }
        });
    }

    @Override
    public void free(String variable) {
        try {
            m_thread.execute(() -> {
                try {
                    m_py.exec("globals().pop('" + variable + "', None)");
                } catch (JepException e) {
                    System.err.println("Could not free " + variable + ": " + e.getMessage());
                }
            });
        } catch (RejectedExecutionException e) {
            // shutting down, which frees everything
        }
    }

    private <T> T await(java.util.concurrent.Callable<T> work) throws Exception {
        try {
            return m_thread.submit(work).get();
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof JepException) {
                throw translate((JepException) cause);
            }
            if (cause instanceof Error) {
                throw (Error) cause;
            }
            throw (Exception) cause;
        }
    }

    /**
     * Turns a Jep exception into a WEKA one. The original is dropped on
     * purpose: it refers to Python objects, and through them to GPU memory.
     */
    private static WekaException translate(JepException e) {
        String message = String.valueOf(e.getMessage());
        WekaException result = message.contains("MemoryError") || message.contains("out_of_memory")
                ? new PythonMemoryException(message) : new WekaException(message);
        result.setStackTrace(e.getStackTrace());
        return result;
    }

    private void shutdown() {
        try {
            m_thread.submit(() -> {
                m_py.exec("stop_dask()");
                m_py.close();
                return null;
            }).get(SHUTDOWN_TIMEOUT_SECONDS, TimeUnit.SECONDS);
        } catch (Exception e) {
            System.err.println("Python did not shut down cleanly: " + e);
        }
        m_thread.shutdown();
    }

    private static String resource(String name) throws IOException {
        try (InputStream in = JepRuntime.class.getResourceAsStream(name)) {
            if (in == null) {
                throw new IOException("Missing resource " + name);
            }
            return readAll(in);
        }
    }

    private static String readAll(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) {
            out.write(buffer, 0, n);
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    /**
     * Copies each attribute into its own direct buffer, which Python can read
     * without another copy. One buffer per attribute, because a buffer can't
     * be larger than 2 GB.
     */
    static FloatBuffer[] toColumns(Instances data) {
        int numInstances = data.numInstances();
        FloatBuffer[] columns = new FloatBuffer[data.numAttributes()];
        for (int j = 0; j < columns.length; j++) {
            columns[j] = ByteBuffer.allocateDirect(Math.multiplyExact(numInstances, Float.BYTES))
                    .order(ByteOrder.nativeOrder()).asFloatBuffer();
        }
        for (int i = 0; i < numInstances; i++) {
            Instance instance = data.instance(i);
            for (int j = 0; j < columns.length; j++) {
                columns[j].put(i, (float) instance.value(j));
            }
        }
        return columns;
    }

    private final class JepSession implements Session {

        @Override
        public void sendInstances(Instances data) throws Exception {
            FloatBuffer[] columns = toColumns(data);
            m_py.exec("begin_data()");
            for (int j = 0; j < columns.length; j++) {
                m_py.invoke("add_column", new DirectNDArray<>(columns[j], columns[j].capacity()),
                        j == data.classIndex());
            }
            m_py.exec("X, Y = end_data()");
        }

        @Override
        public void exec(String script) throws Exception {
            m_py.exec(script);
        }

        @Override
        public String describe(String variable) throws Exception {
            return m_py.getValue("str(" + variable + ")", String.class);
        }

        @Override
        public double[][] getMatrix(String variable) throws Exception {
            NDArray<?> array = (NDArray<?>) m_py.getValue("to_matrix(" + variable + ")");
            double[] values = (double[]) array.getData();
            int columns = array.getDimensions()[1];
            double[][] result = new double[array.getDimensions()[0]][columns];
            for (int i = 0; i < result.length; i++) {
                System.arraycopy(values, i * columns, result[i], 0, columns);
            }
            return result;
        }
    }
}

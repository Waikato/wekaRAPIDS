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

import weka.core.WekaException;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * A Python environment that the user can choose, or can't and why.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
final class PythonEnvironment {

    private final String m_executable;
    private final String m_prefix;
    private final String m_problem;
    private final String m_versions;

    private PythonEnvironment(String executable, String prefix, String problem, String versions) {
        m_executable = executable;
        m_prefix = prefix;
        m_problem = problem;
        m_versions = versions;
    }

    /**
     * Run a python executable to see what its environment has.
     */
    static PythonEnvironment inspect(String command) {
        Properties env;
        try {
            env = JepRuntime.inspect(command);
        } catch (WekaException e) {
            File parent = new File(command).getAbsoluteFile().getParentFile();
            return new PythonEnvironment(command, parent.getParent(), e.getMessage(), "");
        }
        String problem = JepRuntime.problem(env);
        String cuml = env.getProperty("cuml_version");
        return new PythonEnvironment(env.getProperty("executable"), env.getProperty("prefix"),
                problem == null ? null : "It " + problem, "Python " + env.getProperty("python_version")
                + (cuml == null ? "" : ", cuML " + cuml));
    }

    /**
     * Get all environments: the usable ones first, and each only once.
     *
     * @param pathCommand the python in the PATH
     * @param finder      supplies the others
     */
    static List<PythonEnvironment> findAll(String pathCommand, PythonFinder finder) throws InterruptedException {
        List<String> commands = new ArrayList<>(finder.all());
        if (finder.chosen() != null) {
            commands.add(finder.chosen());
        }
        if (finder.override() != null) {
            commands.add(finder.override());
        }
        commands.add(pathCommand);
        List<PythonEnvironment> usable = new ArrayList<>();
        List<PythonEnvironment> others = new ArrayList<>();
        ExecutorService pool = Executors.newFixedThreadPool(Math.min(8, commands.size()));
        try {
            List<Future<PythonEnvironment>> results = new ArrayList<>();
            for (String command : commands) {
                results.add(pool.submit(() -> inspect(command)));
            }
            List<String> prefixes = new ArrayList<>();
            for (Future<PythonEnvironment> result : results) {
                PythonEnvironment env = result.get();
                if (!prefixes.contains(env.prefix())) {
                    prefixes.add(env.prefix());
                    (env.problem() == null ? usable : others).add(env);
                }
            }
        } catch (ExecutionException e) {
            throw new IllegalStateException(e.getCause());
        } finally {
            pool.shutdownNow();
        }
        usable.addAll(others);
        return usable;
    }

    /**
     * Save the user's choice for all classifiers and later sessions.
     *
     * @param finder keeps the choice
     * @param env    the environment, or null to find one automatically
     * @return what to tell the user
     */
    static String choose(PythonFinder finder, PythonEnvironment env) throws IOException {
        finder.choose(env == null ? null : env.executable());
        if (finder.override() != null) {
            return "Saved, but not used while the environment variable " + PythonFinder.VARIABLE + " is set.";
        }
        String running = JepRuntime.runningPrefix();
        String text = env == null ? "Saved. wekaRAPIDS will find an environment automatically."
                : "Saved. wekaRAPIDS will use " + env.prefix() + ".";
        if (running != null && (env == null || !running.equals(env.prefix()))) {
            text += " Python is already running with " + running + ", so please restart WEKA for this to take effect.";
        }
        return text;
    }

    /**
     * @param file an environment, or its python executable
     */
    static File pythonIn(File file) {
        return file.isDirectory() ? new File(file, "bin/python") : file;
    }

    String executable() {
        return m_executable;
    }

    String name() {
        return new File(m_prefix).getName();
    }

    /**
     * @return the directory of the environment
     */
    String prefix() {
        return m_prefix;
    }

    /**
     * @return why it can't be used, or null if it can
     */
    String problem() {
        return m_problem;
    }

    String versions() {
        return m_versions;
    }
}

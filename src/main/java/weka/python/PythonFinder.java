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

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Properties;
import java.util.Set;

/**
 * Finds Python environments with RAPIDS and Jep when WEKA was started from a
 * desktop icon, where the PATH doesn't contain the user's environment.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
final class PythonFinder {

    /**
     * Environment variable with the python command to use, for running WEKA
     * without the GUI
     */
    static final String VARIABLE = "WEKARAPIDS_PYTHON";

    private static final String PYTHON_KEY = "python";

    /**
     * Usual names of conda installations. environments.txt lists only the
     * environments the user created, not those of a shared installation.
     */
    private static final String[] CONDA_DIRS = {".conda", "miniforge3", "mambaforge", "miniconda3",
            "anaconda3", "micromamba", "miniconda", "anaconda", "conda"};

    private final String m_override;
    private final File m_home;
    private final File m_shared;
    private final File m_settings;

    /**
     * @param override the value of {@link #VARIABLE}, or null
     * @param home     the user's home directory
     * @param shared   directory with conda installations for all users
     * @param settings file for the python command that the user chose
     */
    PythonFinder(String override, File home, File shared, File settings) {
        m_override = override == null || override.trim().isEmpty() ? null : override.trim();
        m_home = home;
        m_shared = shared;
        m_settings = settings;
    }

    /**
     * Get the python executables of all conda environments, newest first.
     */
    List<String> all() {
        List<String> result = new ArrayList<>();
        for (File env : condaEnvironments()) {
            if (python(env).canExecute()) {
                result.add(python(env).getPath());
            }
        }
        return result;
    }

    /**
     * Get the python executables of conda environments that seem to have what
     * we need, newest first.
     */
    List<String> candidates() {
        List<String> result = new ArrayList<>();
        for (File env : condaEnvironments()) {
            if (seemsComplete(env)) {
                result.add(python(env).getPath());
            }
        }
        return result;
    }

    /**
     * @return the python command from the environment variable, which comes
     * before everything else, or null
     */
    String override() {
        return m_override;
    }

    /**
     * @return the python executable the user chose in the settings, or null
     */
    String chosen() {
        return settings().getProperty(PYTHON_KEY);
    }

    /**
     * Save the user's choice.
     *
     * @param executable the python executable, or null to find one automatically
     */
    void choose(String executable) throws IOException {
        Properties settings = settings();
        if (executable == null) {
            settings.remove(PYTHON_KEY);
        } else {
            settings.setProperty(PYTHON_KEY, executable);
        }
        Files.createDirectories(m_settings.getParentFile().toPath());
        try (OutputStream out = Files.newOutputStream(m_settings.toPath())) {
            settings.store(out, "wekaRAPIDS: the Python environment chosen under Tools > wekaRAPIDS");
        }
    }

    private Properties settings() {
        Properties settings = new Properties();
        if (m_settings.isFile()) {
            try (InputStream in = Files.newInputStream(m_settings.toPath())) {
                settings.load(in);
            } catch (IOException | IllegalArgumentException e) {
                System.err.println("WARNING: could not read " + m_settings + ": " + e);
            }
        }
        return settings;
    }

    private Set<File> condaEnvironments() {
        Set<File> result = new LinkedHashSet<>();
        File list = new File(m_home, ".conda/environments.txt");
        if (list.isFile()) {
            try {
                // conda appends new environments at the end
                List<String> lines = new ArrayList<>(Files.readAllLines(list.toPath(), StandardCharsets.UTF_8));
                Collections.reverse(lines);
                for (String line : lines) {
                    if (!line.trim().isEmpty()) {
                        result.add(new File(line.trim()));
                    }
                }
            } catch (IOException e) {
                System.err.println("WARNING: could not read " + list + ": " + e);
            }
        }
        for (File parent : new File[]{m_home, m_shared}) {
            for (String conda : CONDA_DIRS) {
                File[] envs = new File(parent, conda + "/envs").listFiles(File::isDirectory);
                if (envs != null) {
                    Arrays.sort(envs, Collections.reverseOrder());
                    result.addAll(Arrays.asList(envs));
                }
            }
        }
        return result;
    }

    private static File python(File env) {
        return new File(env, "bin/python");
    }

    /**
     * Quick look at the installed modules, without running anything.
     */
    private static boolean seemsComplete(File env) {
        File[] libs = new File(env, "lib").listFiles((dir, name) -> name.startsWith("python3"));
        if (libs == null || !python(env).canExecute()) {
            return false;
        }
        for (File lib : libs) {
            File modules = new File(lib, "site-packages");
            if (new File(modules, "jep").isDirectory() && new File(modules, "cuml").isDirectory()) {
                return true;
            }
        }
        return false;
    }
}

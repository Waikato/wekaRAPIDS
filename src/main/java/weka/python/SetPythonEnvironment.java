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

import weka.core.CommandlineRunnable;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;

/**
 * Terminal command for choosing the Python environment of all classifiers:
 * <pre>java -cp weka.jar weka.Run SetPythonEnvironment [environment]</pre>
 * Does the same as {@link PythonEnvironmentPanel} in the GUI.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class SetPythonEnvironment implements CommandlineRunnable {

    private static final String AUTO = "auto";

    private static final String USAGE = "Usage: weka.Run SetPythonEnvironment [environment]\n\n"
            + "Sets the Python environment of all wekaRAPIDS algorithms, like " + PythonEnvironmentPanel.MENU
            + " in the WEKA GUI Chooser.\n\n"
            + "  environment  name of a conda environment, folder of an environment, or its python;\n"
            + "               '" + AUTO + "' to find one automatically\n\n"
            + "Without an environment, lists those that can be used and asks for one.";

    private final PythonFinder m_finder;
    private final BufferedReader m_in;
    private final PrintStream m_out;

    /**
     * Called by weka.Run
     */
    public SetPythonEnvironment() {
        this(JepRuntime.finder(), new BufferedReader(new InputStreamReader(System.in)), System.out);
    }

    SetPythonEnvironment(PythonFinder finder, BufferedReader in, PrintStream out) {
        m_finder = finder;
        m_in = in;
        m_out = out;
    }

    @Override
    public void preExecution() {
    }

    @Override
    public void postExecution() {
    }

    @Override
    public void run(Object toRun, String[] options) throws Exception {
        // weka.Run always reports success, which would mislead scripts. In WEKA's
        // SimpleCLI, which uses another thread, exiting would close the GUI.
        if (!execute(options) && "main".equals(Thread.currentThread().getName())) {
            System.exit(1);
        }
    }

    /**
     * @return whether everything went well
     */
    boolean execute(String[] options) throws IOException, InterruptedException {
        List<String> arguments = new ArrayList<>();
        for (String option : options) {
            if (!option.trim().isEmpty()) { // WEKA blanks the options that it has read
                arguments.add(option.trim());
            }
        }
        if (arguments.isEmpty()) {
            return ask();
        }
        if (arguments.size() > 1 || arguments.get(0).startsWith("-")) {
            m_out.println(USAGE);
            return arguments.get(0).equals("-h") || arguments.get(0).equals("-help");
        }
        return choose(arguments.get(0));
    }

    private boolean ask() throws IOException, InterruptedException {
        List<PythonEnvironment> usable = list();
        while (true) {
            m_out.print("\nNumber, or name or path of another environment (Enter to change nothing): ");
            m_out.flush();
            String answer = m_in.readLine();
            if (answer == null || answer.trim().isEmpty()) {
                m_out.println("Nothing changed.");
                return true;
            }
            answer = answer.trim();
            if (!answer.matches("\\d{1,4}")) {
                if (choose(answer)) {
                    return true;
                }
            } else if (Integer.parseInt(answer) <= usable.size()) {
                int number = Integer.parseInt(answer);
                return save(number == 0 ? null : usable.get(number - 1));
            } else {
                m_out.println("There is no number " + answer + ".");
            }
        }
    }

    /**
     * Print the environments that can be used, numbered from 1.
     */
    private List<PythonEnvironment> list() throws InterruptedException {
        String chosen = m_finder.chosen();
        List<PythonEnvironment> usable = new ArrayList<>();
        int width = 0;
        for (PythonEnvironment env : PythonEnvironment.findAll("python", m_finder)) {
            if (env.problem() == null) {
                usable.add(env);
                width = Math.max(width, env.name().length());
            } else if (env.executable().equals(chosen)) {
                m_out.println("The chosen environment " + env.prefix() + " can't be used. " + env.problem() + "\n");
            }
        }
        m_out.println("Python environments for wekaRAPIDS:");
        m_out.println("  0) Find automatically" + (chosen == null ? "  [chosen]" : ""));
        for (int i = 0; i < usable.size(); i++) {
            PythonEnvironment env = usable.get(i);
            m_out.printf("%3d) %-" + width + "s  %s, %s%s%n", i + 1, env.name(), env.versions(), env.prefix(),
                    env.executable().equals(chosen) ? "  [chosen]" : "");
        }
        if (usable.isEmpty()) {
            m_out.println("Found none with RAPIDS and Jep." + JepRuntime.HELP);
        }
        return usable;
    }

    private boolean choose(String environment) throws IOException {
        if (environment.equals(AUTO)) {
            return save(null);
        }
        PythonEnvironment env = PythonEnvironment.inspect(command(environment));
        if (env.problem() != null) {
            m_out.println("Nothing changed: " + env.prefix() + " can't be used. " + env.problem() + JepRuntime.HELP);
            return false;
        }
        return save(env);
    }

    /**
     * Get the python of an environment. Like in conda, something without a slash
     * is a name first.
     */
    private String command(String environment) {
        if (!environment.contains("/")) {
            for (String python : m_finder.all()) {
                if (new File(python).getParentFile().getParentFile().getName().equals(environment)) {
                    return python;
                }
            }
        }
        return PythonEnvironment.pythonIn(new File(environment)).getPath();
    }

    private boolean save(PythonEnvironment env) {
        try {
            m_out.println(PythonEnvironment.choose(m_finder, env));
            return true;
        } catch (IOException e) {
            m_out.println("Could not save the choice: " + e);
            return false;
        }
    }
}

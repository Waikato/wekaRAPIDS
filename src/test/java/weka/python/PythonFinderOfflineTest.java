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

import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import weka.core.WekaException;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.PrintStream;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import static org.junit.Assert.*;

/**
 * Tests for finding a Python environment when none is in the PATH.
 */
public class PythonFinderOfflineTest {

    @Rule
    public TemporaryFolder m_tmp = new TemporaryFolder();

    private File m_home;
    private File m_shared;
    private PythonFinder m_finder;

    @Before
    public void setUp() throws IOException {
        m_home = m_tmp.newFolder("home");
        m_shared = m_tmp.newFolder("opt");
        m_finder = finder(null);
    }

    private PythonFinder finder(String override) {
        return new PythonFinder(override, m_home, m_shared, new File(m_home, "wekafiles/props/wekaRAPIDS.props"));
    }

    /**
     * Make an environment whose python prints the given jep version.
     */
    private static String env(File dir, String jepVersion, String... modules) throws IOException {
        for (String module : modules) {
            assertTrue(new File(dir, "lib/python3.12/site-packages/" + module).mkdirs());
        }
        File python = new File(dir, "bin/python");
        Files.createDirectories(python.getParentFile().toPath());
        Files.write(python.toPath(), ("#!/bin/sh\necho missing=\necho prefix=" + dir + "\necho executable=" + python
                + "\necho jep_version=" + jepVersion + "\n").getBytes(StandardCharsets.UTF_8));
        assertTrue(python.setExecutable(true));
        return python.getPath();
    }

    private void list(File... envs) throws IOException {
        StringBuilder text = new StringBuilder();
        for (File env : envs) {
            text.append(env).append("\n");
        }
        File file = new File(m_home, ".conda/environments.txt");
        Files.createDirectories(file.getParentFile().toPath());
        Files.write(file.toPath(), text.toString().getBytes(StandardCharsets.UTF_8));
    }

    @Test
    public void findsNothingInAnEmptyHome() {
        assertEquals(Collections.emptyList(), m_finder.candidates());
    }

    @Test
    public void findsCompleteListedEnvironmentsNewestFirst() throws IOException {
        File older = new File(m_tmp.getRoot(), "a/older");
        File newer = new File(m_tmp.getRoot(), "b/newer");
        File noJep = new File(m_tmp.getRoot(), "c");
        String p1 = env(older, "4.4.0", "jep", "cuml");
        String p2 = env(newer, "4.4.0", "jep", "cuml");
        env(noJep, "4.4.0", "cuml");
        list(older, newer, noJep, new File("/deleted"));
        assertEquals(Arrays.asList(p2, p1), m_finder.candidates());
    }

    @Test
    public void findsSharedEnvironments() throws IOException {
        String p = env(new File(m_shared, "miniforge3/envs/rapids"), "4.4.0", "jep", "cuml");
        assertEquals(Collections.singletonList(p), m_finder.candidates());
    }

    @Test
    public void theChoiceIsSavedAndComesFirst() throws Exception {
        String chosen = env(new File(m_tmp.getRoot(), "a"), JepRuntime.JEP_VERSION, "jep", "cuml");
        String path = env(new File(m_tmp.getRoot(), "b"), JepRuntime.JEP_VERSION, "jep", "cuml");
        assertNull(m_finder.chosen());
        m_finder.choose(chosen);
        assertEquals(chosen, m_finder.chosen());
        assertEquals(chosen, JepRuntime.findEnvironment(path, m_finder).getProperty("executable"));
        m_finder.choose(null);
        assertNull(m_finder.chosen());
        assertEquals(path, JepRuntime.findEnvironment(path, m_finder).getProperty("executable"));
    }

    @Test
    public void aChoiceThatFailsIsNotReplacedSilently() throws Exception {
        String path = env(new File(m_tmp.getRoot(), "b"), JepRuntime.JEP_VERSION, "jep", "cuml");
        m_finder.choose("/deleted/bin/python");
        try {
            JepRuntime.findEnvironment(path, m_finder);
            fail();
        } catch (WekaException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("/deleted/bin/python")
                    && e.getMessage().contains("Tools > wekaRAPIDS"));
        }
    }

    @Test
    public void listsAllEnvironmentsUsableOnesFirstAndOnce() throws Exception {
        File good = new File(m_tmp.getRoot(), "good");
        File wrongJep = new File(m_tmp.getRoot(), "wrong");
        String python = env(good, JepRuntime.JEP_VERSION, "jep", "cuml");
        env(wrongJep, "4.2.2");
        list(good, wrongJep);
        m_finder.choose(python);
        List<PythonEnvironment> found = PythonEnvironment.findAll("/no/such/python", m_finder);
        assertEquals(3, found.size());
        assertEquals(good.getPath(), found.get(0).prefix());
        assertNull(found.get(0).problem());
        assertTrue(found.get(1).problem().contains("4.2.2"));
        assertTrue(found.get(2).problem().contains("/no/such/python"));
    }

    @Test
    public void theEnvironmentVariableComesBeforeTheChoice() throws Exception {
        String chosen = env(new File(m_tmp.getRoot(), "a"), JepRuntime.JEP_VERSION, "jep", "cuml");
        String variable = env(new File(m_tmp.getRoot(), "b"), JepRuntime.JEP_VERSION, "jep", "cuml");
        m_finder.choose(chosen);
        assertEquals(variable, JepRuntime.findEnvironment("python", finder(variable)).getProperty("executable"));
        assertEquals(chosen, JepRuntime.findEnvironment("python", finder(" ")).getProperty("executable"));
        try {
            JepRuntime.findEnvironment("python", finder("/no/such/python"));
            fail();
        } catch (WekaException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("WEKARAPIDS_PYTHON")
                    && e.getMessage().contains("/no/such/python"));
        }
        PythonEnvironmentPanel panel = new PythonEnvironmentPanel(finder(variable));
        panel.select(0);
        panel.use();
        assertTrue(panel.message(), panel.message().contains("WEKARAPIDS_PYTHON"));
    }

    private String terminal(boolean success, String input, String... options) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        assertEquals(success, new SetPythonEnvironment(m_finder, new BufferedReader(new StringReader(input)),
                new PrintStream(out, true)).execute(options));
        return out.toString();
    }

    @Test
    public void terminalCommandListsEnvironmentsAndAsks() throws Exception {
        File good = new File(m_tmp.getRoot(), "good");
        File wrongJep = new File(m_tmp.getRoot(), "wrong");
        String python = env(good, JepRuntime.JEP_VERSION, "jep", "cuml");
        env(wrongJep, "4.2.2");
        list(good, wrongJep);

        String out = terminal(true, "\n");
        assertTrue(out, out.contains("0) Find automatically  [chosen]") && out.contains("1) good")
                && !out.contains("wrong") && out.contains("Nothing changed"));
        terminal(true, ""); // no input at all, such as in a script
        assertNull(m_finder.chosen());

        out = terminal(true, "99\nwrong\n1\n");
        assertTrue(out, out.contains("no number 99") && out.contains("can't be used") && out.contains("Saved"));
        assertEquals(python, m_finder.chosen());
        out = terminal(true, "0\n");
        assertTrue(out, out.contains(good.getPath() + "  [chosen]"));
        assertNull(m_finder.chosen());

        m_finder.choose("/deleted/bin/python");
        out = terminal(true, "\n");
        assertTrue(out, out.contains("chosen environment /deleted can't be used") && !out.contains("[chosen]"));
        list(wrongJep);
        out = terminal(true, "\n");
        assertTrue(out, out.contains("Found none"));
    }

    @Test
    public void terminalCommandTakesANameAFolderOrAPython() throws Exception {
        File good = new File(m_tmp.getRoot(), "good");
        File wrongJep = new File(m_tmp.getRoot(), "wrong");
        String python = env(good, JepRuntime.JEP_VERSION, "jep", "cuml");
        env(wrongJep, "4.2.2");
        list(good, wrongJep);
        for (String environment : new String[]{"good", good.getPath(), python}) {
            m_finder.choose(null);
            terminal(true, "", environment, "");
            assertEquals(python, m_finder.chosen());
        }
        // these must not change the choice
        assertTrue(terminal(false, "", "wrong").contains("4.2.2"));
        terminal(false, "", "/no/such/environment");
        assertTrue(terminal(false, "", "good", "wrong").contains("Usage"));
        assertTrue(terminal(true, "", "-h").contains("Usage"));
        assertEquals(python, m_finder.chosen());
        terminal(true, "", "auto");
        assertNull(m_finder.chosen());
    }

    @Test
    public void messagesNameTheRightMenu() {
        SettingsPanel settings = new SettingsPanel();
        assertEquals("wekaRAPIDS", settings.getMenuEntryText());
        assertEquals("Tools > wekaRAPIDS > Python environment", PythonEnvironmentPanel.MENU);
    }

    @Test
    public void environmentsCanBeChosenInThePanel() throws Exception {
        File good = new File(m_tmp.getRoot(), "good");
        File wrongJep = new File(m_tmp.getRoot(), "wrong");
        String python = env(good, JepRuntime.JEP_VERSION, "jep", "cuml");
        env(wrongJep, "4.2.2");
        PythonEnvironmentPanel panel = new PythonEnvironmentPanel(m_finder);
        panel.show(Collections.singletonList(PythonEnvironment.inspect(PythonEnvironment.pythonIn(wrongJep)
                .getPath())));
        panel.select(1);
        assertFalse(panel.canUse());
        assertTrue(panel.message(), panel.message().contains("4.2.2"));

        panel.addAndSelect(PythonEnvironment.inspect(PythonEnvironment.pythonIn(good).getPath()));
        assertEquals(3, panel.table().getRowCount());
        assertEquals("Ready", panel.table().getValueAt(1, 2));
        assertTrue(panel.canUse());
        panel.use();
        assertEquals(python, m_finder.chosen());
        assertEquals("Chosen", panel.table().getValueAt(1, 2));

        panel.select(0);
        panel.use();
        assertNull(m_finder.chosen());
    }

    @Test
    public void skipsEnvironmentsThatFailTheCheck() throws Exception {
        File good = new File(m_tmp.getRoot(), "good");
        File wrongJep = new File(m_tmp.getRoot(), "wrong");
        env(good, JepRuntime.JEP_VERSION, "jep", "cuml");
        env(wrongJep, "4.2.2", "jep", "cuml");
        list(good, wrongJep);
        assertEquals(good.getPath(),
                JepRuntime.findEnvironment("/no/such/python", m_finder).getProperty("prefix"));
    }

    @Test
    public void pythonInThePathComesFirst() throws Exception {
        File path = new File(m_tmp.getRoot(), "path");
        File other = new File(m_tmp.getRoot(), "other");
        String command = env(path, JepRuntime.JEP_VERSION, "jep", "cuml");
        env(other, JepRuntime.JEP_VERSION, "jep", "cuml");
        list(other);
        assertEquals(path.getPath(), JepRuntime.findEnvironment(command, m_finder).getProperty("prefix"));
    }

    @Test
    public void explainsWhatWasTried() throws Exception {
        File wrongJep = new File(m_tmp.getRoot(), "wrong");
        env(wrongJep, "4.2.2", "jep", "cuml");
        list(wrongJep);
        try {
            JepRuntime.findEnvironment("/no/such/python", m_finder);
            fail();
        } catch (WekaException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("/no/such/python")
                    && e.getMessage().contains("4.2.2") && e.getMessage().contains("Tools > wekaRAPIDS"));
        }
    }
}

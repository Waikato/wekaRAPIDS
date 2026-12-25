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

import weka.gui.GUIChooser;

import javax.swing.JMenuBar;
import javax.swing.JPanel;
import javax.swing.JTabbedPane;
import javax.swing.SwingUtilities;
import java.awt.BorderLayout;
import java.awt.Window;

/**
 * Window with the settings of wekaRAPIDS, opened from the Tools menu of the WEKA
 * GUI Chooser. Each group of settings has its own tab.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public class SettingsPanel extends JPanel implements GUIChooser.GUIChooserMenuPlugin {

    private static final long serialVersionUID = 3380276124098157243L;

    private static final String TITLE = "wekaRAPIDS";

    /**
     * Where users find this window, for messages
     */
    static final String MENU = "Tools > " + TITLE;

    /**
     * The window this panel is in; WEKA makes a new one each time
     */
    private transient Window m_window;

    /**
     * Called by WEKA when it starts, so this must not take long. Tabs should
     * load what they show in addNotify, which is called when the window opens.
     */
    public SettingsPanel() {
        super(new BorderLayout());
        JTabbedPane tabs = new JTabbedPane();
        tabs.addTab(PythonEnvironmentPanel.TITLE, new PythonEnvironmentPanel(JepRuntime.finder()));
        add(tabs, BorderLayout.CENTER);
    }

    @Override
    public String getApplicationName() {
        return TITLE;
    }

    @Override
    public Menu getMenuToDisplayIn() {
        return Menu.TOOLS;
    }

    @Override
    public String getMenuEntryText() {
        return TITLE;
    }

    @Override
    public JMenuBar getMenuBar() {
        return null;
    }

    @Override
    public void addNotify() {
        super.addNotify();
        Window window = SwingUtilities.getWindowAncestor(this);
        if (window == m_window) {
            return;
        }
        if (m_window != null) {
            m_window.dispose(); // opened twice; this panel has moved to the new window
        }
        m_window = window;
        // WEKA makes the window much larger than needed after this
        SwingUtilities.invokeLater(() -> {
            window.setSize(880, 520);
            window.setLocationRelativeTo(null);
        });
    }
}

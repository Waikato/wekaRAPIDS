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

import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.JButton;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTable;
import javax.swing.JTextArea;
import javax.swing.ListSelectionModel;
import javax.swing.SwingWorker;
import javax.swing.UIManager;
import javax.swing.table.AbstractTableModel;
import javax.swing.table.DefaultTableCellRenderer;
import java.awt.BorderLayout;
import java.awt.Component;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;

/**
 * Settings for choosing the Python environment of all classifiers.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
class PythonEnvironmentPanel extends JPanel {

    private static final long serialVersionUID = 6219035110943385461L;

    static final String TITLE = "Python environment";

    /**
     * Where users find these settings, for messages
     */
    static final String MENU = SettingsPanel.MENU + " > " + TITLE;

    private static final String[] COLUMNS = {"Environment", "Contents", "Status", "Location"};

    private final transient PythonFinder m_finder;

    /**
     * The environments below the first row, which is for finding one
     * automatically
     */
    private final transient List<PythonEnvironment> m_environments = new ArrayList<>();

    /**
     * The saved choice, or null for finding an environment automatically
     */
    private String m_chosen;

    private final Model m_model = new Model();
    private final JTable m_table = new JTable(m_model);
    private final JTextArea m_message = new JTextArea(3, 40);
    private final JButton m_use = new JButton("Use selected");
    private final JButton m_browse = new JButton("Add other...");
    private final JButton m_refresh = new JButton("Refresh");

    PythonEnvironmentPanel(PythonFinder finder) {
        super(new BorderLayout(8, 8));
        m_finder = finder;
        setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
        add(new JLabel(finder.override() == null ? "Choose the Python environment for all wekaRAPIDS algorithms."
                : "<html>The environment variable " + PythonFinder.VARIABLE + " is set, so wekaRAPIDS uses "
                + finder.override() + " and not the choice made here.</html>"), BorderLayout.NORTH);

        m_table.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);
        m_table.setRowHeight(m_table.getRowHeight() + 6);
        m_table.setDefaultRenderer(Object.class, new Renderer());
        m_table.getSelectionModel().addListSelectionListener(e -> selectionChanged());
        int[] widths = {150, 150, 170, 330};
        for (int i = 0; i < widths.length; i++) {
            m_table.getColumnModel().getColumn(i).setPreferredWidth(widths[i]);
        }
        add(new JScrollPane(m_table), BorderLayout.CENTER);

        m_message.setEditable(false);
        m_message.setLineWrap(true);
        m_message.setWrapStyleWord(true);
        m_message.setOpaque(false);
        m_message.setFont(UIManager.getFont("Label.font"));
        JPanel buttons = new JPanel();
        buttons.setLayout(new BoxLayout(buttons, BoxLayout.X_AXIS));
        buttons.add(m_browse);
        buttons.add(Box.createHorizontalStrut(6));
        buttons.add(m_refresh);
        buttons.add(Box.createHorizontalGlue());
        buttons.add(m_use);
        JPanel south = new JPanel(new BorderLayout(8, 8));
        south.add(m_message, BorderLayout.CENTER);
        south.add(buttons, BorderLayout.SOUTH);
        add(south, BorderLayout.SOUTH);

        m_use.addActionListener(e -> use());
        m_browse.addActionListener(e -> browse());
        m_refresh.addActionListener(e -> refresh());
        m_use.setEnabled(false);
    }

    /**
     * Called when the window opens.
     */
    @Override
    public void addNotify() {
        super.addNotify();
        refresh();
    }

    private void refresh() {
        inBackground("Looking for Python environments...", () -> PythonEnvironment.findAll("python", m_finder),
                found -> {
                    show(found);
                    selectChosen();
                });
    }

    void show(List<PythonEnvironment> environments) {
        m_environments.clear();
        m_environments.addAll(environments);
        m_chosen = m_finder.chosen();
        m_model.fireTableDataChanged();
    }

    void selectChosen() {
        int row = 0;
        for (int i = 0; m_chosen != null && i < m_environments.size(); i++) {
            if (m_chosen.equals(m_environments.get(i).executable())) {
                row = i + 1;
            }
        }
        select(row);
    }

    void select(int row) {
        m_table.setRowSelectionInterval(row, row);
        m_table.scrollRectToVisible(m_table.getCellRect(row, 0, true));
        selectionChanged();
    }

    /**
     * @return the environment in the selected row, or null for the first row
     */
    private PythonEnvironment selected() {
        int row = m_table.getSelectedRow();
        return row <= 0 ? null : m_environments.get(row - 1);
    }

    private void selectionChanged() {
        if (m_table.getSelectedRow() < 0) {
            m_use.setEnabled(false);
            return;
        }
        PythonEnvironment env = selected();
        m_use.setEnabled(env == null || env.problem() == null);
        if (env == null) {
            m_message.setText("wekaRAPIDS uses the python in the PATH if it has RAPIDS and Jep, and otherwise the "
                    + "newest conda environment that has them.");
        } else if (env.problem() == null) {
            m_message.setText("This environment has everything that is needed.");
        } else {
            m_message.setText("This environment can't be used. " + env.problem() + JepRuntime.HELP);
        }
    }

    void use() {
        try {
            m_message.setText(PythonEnvironment.choose(m_finder, selected()));
        } catch (IOException e) {
            m_message.setText("Could not save the choice: " + e);
            return;
        }
        m_chosen = m_finder.chosen();
        m_model.fireTableRowsUpdated(0, m_model.getRowCount() - 1);
    }

    private void browse() {
        JFileChooser chooser = new JFileChooser();
        chooser.setDialogTitle("Choose the folder of an environment, or its python program");
        chooser.setFileSelectionMode(JFileChooser.FILES_AND_DIRECTORIES);
        chooser.setFileHidingEnabled(false); // environments are often in hidden folders
        if (chooser.showDialog(this, "Add") == JFileChooser.APPROVE_OPTION) {
            add(chooser.getSelectedFile());
        }
    }

    private void add(File file) {
        String command = PythonEnvironment.pythonIn(file).getPath();
        inBackground("Checking " + command + "...", () -> PythonEnvironment.inspect(command), this::addAndSelect);
    }

    void addAndSelect(PythonEnvironment env) {
        int row = -1;
        for (int i = 0; i < m_environments.size(); i++) {
            if (m_environments.get(i).prefix().equals(env.prefix())) {
                row = i;
            }
        }
        if (row < 0) {
            m_environments.add(0, env);
            row = 0;
        } else {
            m_environments.set(row, env);
        }
        m_model.fireTableDataChanged();
        select(row + 1);
    }

    private interface Work<T> {
        T run() throws Exception;
    }

    private <T> void inBackground(String message, Work<T> work, java.util.function.Consumer<T> whenDone) {
        setBusy(true);
        m_message.setText(message);
        new SwingWorker<T, Void>() {
            @Override
            protected T doInBackground() throws Exception {
                return work.run();
            }

            @Override
            protected void done() {
                setBusy(false);
                try {
                    whenDone.accept(get());
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } catch (ExecutionException e) {
                    m_message.setText("Could not check the Python environments: " + e.getCause());
                }
            }
        }.execute();
    }

    private void setBusy(boolean busy) {
        m_table.setEnabled(!busy);
        m_browse.setEnabled(!busy);
        m_refresh.setEnabled(!busy);
        m_use.setEnabled(false);
    }

    String message() {
        return m_message.getText();
    }

    boolean canUse() {
        return m_use.isEnabled();
    }

    JTable table() {
        return m_table;
    }

    private final class Model extends AbstractTableModel {

        private static final long serialVersionUID = 4120873345120955413L;

        @Override
        public int getRowCount() {
            return m_environments.size() + 1;
        }

        @Override
        public int getColumnCount() {
            return COLUMNS.length;
        }

        @Override
        public String getColumnName(int column) {
            return COLUMNS[column];
        }

        @Override
        public Object getValueAt(int row, int column) {
            if (row == 0) {
                return column == 0 ? "Find automatically" : column == 2 && m_chosen == null ? "Chosen" : "";
            }
            PythonEnvironment env = m_environments.get(row - 1);
            switch (column) {
                case 0:
                    return env.name();
                case 1:
                    return env.versions();
                case 2:
                    List<String> status = new ArrayList<>();
                    if (env.executable().equals(m_chosen)) {
                        status.add("Chosen");
                    }
                    if (env.prefix().equals(JepRuntime.runningPrefix())) {
                        status.add("in use now");
                    }
                    if (env.problem() != null) {
                        status.add("can't be used");
                    } else if (status.isEmpty()) {
                        status.add("Ready");
                    }
                    String text = String.join(", ", status);
                    return Character.toUpperCase(text.charAt(0)) + text.substring(1);
                default:
                    return env.prefix();
            }
        }
    }

    /**
     * Shows environments that can't be used in gray.
     */
    private final class Renderer extends DefaultTableCellRenderer {

        private static final long serialVersionUID = 2784510286640911374L;

        @Override
        public Component getTableCellRendererComponent(JTable table, Object value, boolean selected, boolean focus,
                                                       int row, int column) {
            super.getTableCellRendererComponent(table, value, selected, false, row, column);
            if (!selected) {
                boolean usable = row == 0 || m_environments.get(row - 1).problem() == null;
                setForeground(usable ? table.getForeground() : UIManager.getColor("Label.disabledForeground"));
            }
            setToolTipText(value.toString().isEmpty() ? null : value.toString());
            return this;
        }
    }
}

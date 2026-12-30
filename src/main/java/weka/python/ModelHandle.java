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

import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.Serializable;
import java.lang.ref.PhantomReference;
import java.lang.ref.ReferenceQueue;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/**
 * Owns a Python variable holding a trained model. The variable is deleted once
 * every handle for it has been released or garbage-collected. A copy made by
 * serialization shares the model while it is still in memory; in another JVM,
 * or after the model was freed, the copy is not live.
 *
 * @author Justin Liu (justin{[dot]}l{[at]}waikato{[dot]}ac{[dot]}nz)
 */
public final class ModelHandle implements Serializable {

    private static final long serialVersionUID = 5291184017346237753L;

    /**
     * How long to wait for the garbage collector to hand over dead handles
     */
    private static final long COLLECT_TIMEOUT_MS = 1000;

    /**
     * Models in memory by variable name. Also the lock for all static state.
     */
    private static final Map<String, Model> MODELS = new HashMap<>();

    /**
     * Keeps the phantom references themselves reachable
     */
    private static final Set<Owner> OWNERS = new HashSet<>();

    private static final ReferenceQueue<ModelHandle> DEAD = new ReferenceQueue<>();

    static {
        Thread t = new Thread(ModelHandle::releaseDeadHandles, "wekaRAPIDS-model-cleaner");
        t.setDaemon(true);
        t.start();
    }

    private static final class Model {
        private final PythonRuntime runtime;
        private int owners;

        private Model(PythonRuntime runtime) {
            this.runtime = runtime;
        }
    }

    private static final class Owner extends PhantomReference<ModelHandle> {
        private final String variable;

        private Owner(ModelHandle handle) {
            super(handle, DEAD);
            variable = handle.m_variable;
        }

        private void release() {
            synchronized (MODELS) {
                if (!OWNERS.remove(this)) {
                    return;
                }
                Model model = MODELS.get(variable);
                if (--model.owners == 0) {
                    MODELS.remove(variable);
                    model.runtime.free(variable);
                    MODELS.notifyAll();
                }
            }
        }
    }

    private final String m_variable;

    private transient Owner m_owner;

    /**
     * @param prefix  start of the variable name
     * @param runtime where the model will be created
     */
    public ModelHandle(String prefix, PythonRuntime runtime) {
        m_variable = prefix + "_" + UUID.randomUUID().toString().replace("-", "");
        synchronized (MODELS) {
            MODELS.put(m_variable, new Model(runtime));
            own();
        }
    }

    private void own() {
        MODELS.get(m_variable).owners++;
        m_owner = new Owner(this);
        OWNERS.add(m_owner);
    }

    private void readObject(ObjectInputStream in) throws IOException, ClassNotFoundException {
        in.defaultReadObject();
        synchronized (MODELS) {
            if (MODELS.containsKey(m_variable)) {
                own();
            }
        }
    }

    /**
     * @return the Python variable that holds the model
     */
    public String variable() {
        return m_variable;
    }

    /**
     * @return true if the model is in memory
     */
    public boolean isLive() {
        synchronized (MODELS) {
            return OWNERS.contains(m_owner);
        }
    }

    /**
     * Gives up the model without waiting for garbage collection.
     */
    public void release() {
        if (m_owner != null) {
            m_owner.release();
        }
    }

    /**
     * Runs the garbage collector, because small unreachable handles can keep
     * large models in GPU memory without Java noticing any pressure.
     *
     * @return true if at least one model was freed
     */
    public static boolean collectUnreachable() throws InterruptedException {
        synchronized (MODELS) {
            int before = MODELS.size();
            System.gc();
            long end = System.nanoTime() + COLLECT_TIMEOUT_MS * 1000000L;
            while (MODELS.size() >= before) {
                long left = (end - System.nanoTime()) / 1000000L;
                if (left <= 0) {
                    return false;
                }
                MODELS.wait(left);
            }
            return true;
        }
    }

    private static void releaseDeadHandles() {
        while (true) {
            try {
                ((Owner) DEAD.remove()).release();
            } catch (InterruptedException e) {
                return;
            }
        }
    }
}

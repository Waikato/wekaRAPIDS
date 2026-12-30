# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

wekaRAPIDS is a WEKA package that exposes GPU-accelerated RAPIDS cuML learners as WEKA classifiers. Python is embedded in the JVM through Jep. User documentation: `README.md`. The website of the larger project, https://waikato.github.io/acceleratedWEKA/, still describes version 0.1.

## Commands

Java source/target level is 1.8, and the package must run on JDK 8 and later. Maven output directories are non-standard: classes go to `build/classes`, tests to `build/testcases`, and jars and `surefire-reports` to `dist/`.

```bash
mvn compile
mvn test                             # offline tests: no GPU or Python needed; takes seconds
mvn test -Dtest=CuMLOfflineTest      # one class
mvn test -P gpu-tests                # also runs *GpuTest (needs CUDA and an environment with RAPIDS and Jep; WEKARAPIDS_PYTHON selects it)
mvn package -P no-tests              # skip tests
```

- Select tests by class only. Surefire is pinned to 2.7.2, where `-Dtest=Class#method` matches nothing and fails the build.
- Test stdout is redirected to `dist/surefire-reports/*-output.txt`.

Build the installable WEKA package (`dist/wekaRAPIDS.zip`) with Ant, which takes its classpath from `lib/*.jar`:

```bash
mvn dependency:copy-dependencies     # fills lib/ (git-ignored)
ant -f build_package.xml make_package
```

- `lib/` keeps old jars when dependencies change, so empty it first (keep `.gitkeep`).
- `make_package` moves every `dist/*.jar` into the package, so clear out jars left by `mvn package` first.
- Never run the Ant `superclean` target: it deletes `src/main/java`.

To release, set `Version`, `Date`, `Changes` and `PackageURL` in `Description.props`, then push the tag `v<Version>` to `Waikato/wekaRAPIDS`. `.github/workflows/release.yml` runs the offline tests, builds the zip and publishes it as a GitHub release; it fails if the version or URL doesn't match the tag. It has no GPU, so run the GPU tests before tagging.

`test.sh` is an end-to-end run of most learners. It needs the package installed, a GPU, and `WEKA_CP`; see its header.

## Architecture

**Classifier layer (`weka.classifiers.rapids`).** One class per cuML estimator, named `CuML` + cuML's class name; the base class derives the Python name from it. A class holds only its settings (annotated getters), a description, and `addArguments`, which turns the settings into constructor arguments (`CuMLArguments`). `AbstractCuMLClassifier` has everything else: general options, preprocessing (missing values, nominal to binary), training, prediction, and the ZeroR fallback. `AbstractCuMLDaskClassifier` adds the `-dask` flag for estimators that also have a Dask version. Pairs that share settings have their own base (`AbstractCuMLForest`, `AbstractCuMLSVM`, ...).

**Python layer (`weka.python`).** Classifiers use only the `PythonRuntime` interface; tests replace it with `FakeRuntime` by overriding `runtime()`. `JepRuntime` is the real one. `ModelHandle` owns the Python variable of a trained model and frees it when the last handle is released or garbage-collected.

**Finding Python.** There is one environment for all classifiers. `JepRuntime` uses the environment variable `WEKARAPIDS_PYTHON` (for a single run), else the one chosen in `PythonEnvironmentPanel` or with the terminal command `SetPythonEnvironment` (both save through `PythonEnvironment.choose`; for variable and choice: an error if that fails, never a silent replacement), else the `python` in the PATH, else what `PythonFinder` finds. This has to work when WEKA is started from a desktop icon, which is the most common way. The panel is a tab of `SettingsPanel`, the window under Tools > wekaRAPIDS in the GUI Chooser (registered in `PluginManager.props`). New groups of settings go there as further tabs. WEKA creates the window's content at every start, so constructors must be fast.

**Python side.** `check_env.py` runs in the user's `python` before anything is embedded. `bootstrap.py` runs once in the embedded interpreter and defines the helpers (`start_dask`, `to_matrix`, ...). Both are resources in the jar, next to `JepRuntime`.

**Training and prediction flow.** `Session.sendInstances` copies each attribute into a direct float32 buffer and defines `X` (cuDF DataFrame) and `Y` (cuDF Series). The generated script uses those names and leaves predictions in `preds`, which `getMatrix` fetches as `double[][]`. All three are cleared after each task.

## Things to know before changing code

- **One Python per JVM.** CPython can't be restarted or switched to another environment, and Jep only works on the thread that created the interpreter. All Python work runs on the `wekaRAPIDS-python` thread, one task at a time.
- **Never let a `JepException` out of `JepRuntime`.** It holds Python objects, and through them GPU memory.
- **Two workarounds in `bootstrap.py` are essential.** `CONDA_PREFIX` must be set before importing CuPy, or it compiles against any system CUDA. The RAPIDS libraries must be preloaded, because their conda packages rely on the RPATH of conda's `python`.
- **The Jep version is fixed in three places**: `pom.xml`, `JepRuntime.JEP_VERSION` and the README. The user's environment must have the same version.
- **Python exceptions fail a build; stderr output does not.**
- **The trained model exists only in Python.** A serialized WEKA model does not contain it; a copy made in the same JVM shares it while it is alive.
- **cuML's Dask versions (26.12) can silently ignore settings.** KNN ignores `metric`, LogisticRegression ignores `class_weight`, and LinearRegression gives wrong results with `positive`. Such settings go through `CuMLArguments.singleGpuOnly`, which refuses them. `CuMLSettingsGpuTest` compares every setting between one GPU and Dask.
- **Other cuML limits seen with 26.12**: Dask `predict_proba` of KNeighborsClassifier is unreliable on Dask cuDF frames (so it gets Dask arrays), Dask LinearRegression and Ridge need two or more attributes, Dask LogisticRegression and MultinomialNB have no usable `predict_proba`, MultinomialNB and ComplementNB reject negative values, and Dask Lasso is really an elastic net (so it gets `l1_ratio=1.0`).
- **WEKA's option parser silently ignores true/false values and misspelled enum names.** `AbstractCuMLClassifier.setOptions` reads those itself. Option names are cuML's names; avoid single letters, because `weka.classifiers.Evaluation` takes many of them.
- **Adding a learner**: add a class (copy a similar one) and list it in the test class `AllLearners`. An offline test fails if it's missing there, and the GPU tests then cover it. Enum constants must be cuML's exact names; `none` becomes `None`. Settings must have cuML's defaults (exception: `random_state` is 1).
- `CuMLOfflineTest` asserts the exact text of some generated scripts, so intended script changes need matching test updates.

 ## Commit messages

 * SHOULD use conventional commit messages. You MAY introduce breaking changes, but MUST
   NOT include `!` or `BREAKING CHANGE` in the commit message since we are pre v1.0.0.
 * MUST NOT add `Co-Authored-By: Claude <noreply@anthropic.com>` (or similar) to commit messages.
 * MUST add `Assisted-by: AGENT_NAME:MODEL_VERSION [TOOL1] [TOOL2] ...` to the end of
   commit messages and PR descriptions.
     * `AGENT_NAME` is the name of the harness (/tool/framework)
     * `MODEL_VERSION` is the specific model version. SHOULD be as specific as possible
        including model family, version, and size.
     * `[TOOL1] [TOOL2]` are optional agent developer tools or MCP. SHOULD NOT include
        basic developer tools.
     * Example: `Assisted-by: claude-code:claude-sonnet-4.6 github-mcp-server`
     * Example: `Assisted-by: copilot:gemini-3.7-flash`

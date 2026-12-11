//! Guards of the task table and the CI workflows. They run as the tests of
//! this crate, in `cargo xtask self-check`.
//!
//! - Each `run:` step of a workflow is one `cargo xtask <task>` line, and
//!   the task exists. The workflows hold no other logic.
//! - Each task runs in a workflow, or is in [`repo::LOCAL`]. A move to a new
//!   task cannot drop a CI gate.
//! - The cargo alias and the git hooks call this binary.

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use smop::prelude::*;

    use crate::{CI_TASK, LIST_TASK, REQUIRED, Step, repo, repo_root, task};

    fn files_in(dir: &Path) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_file())
            .collect();
        files.sort();
        files
    }

    fn workflows() -> Vec<PathBuf> {
        files_in(&repo_root().join(".github/workflows"))
            .into_iter()
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext == "yml" || ext == "yaml")
            })
            .collect()
    }

    /// The value of a `run:` key, or `None` for another line.
    fn run_value(line: &str) -> Option<&str> {
        let line = line.trim_start();
        let line = line.strip_prefix("- ").unwrap_or(line).trim_start();
        line.strip_prefix("run:").map(str::trim)
    }

    /// The task of a `cargo xtask <task> ...` command line.
    fn xtask_task(value: &str) -> Option<&str> {
        let value = value.trim_matches(|c| c == '"' || c == '\'');
        let mut words = value.split_whitespace();
        (words.next() == Some("cargo") && words.next() == Some("xtask"))
            .then(|| words.next())
            .flatten()
    }

    /// Each `run:` value of each workflow, with its file and line.
    fn run_steps() -> Vec<(String, String)> {
        workflows()
            .iter()
            .flat_map(|path| {
                let text = fs::read_string(path).unwrap();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                text.lines()
                    .enumerate()
                    .filter_map(|(n, line)| {
                        run_value(line).map(|value| (format!("{name}:{}", n + 1), value.to_owned()))
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn the_cli_is_valid() {
        crate::command().debug_assert();
    }

    #[test]
    fn each_required_task_exists_once() {
        for name in REQUIRED {
            assert!(task(name).is_some(), "no task {name}");
        }
        for (n, task) in repo::TASKS.iter().enumerate() {
            assert!(
                repo::TASKS[n + 1..]
                    .iter()
                    .all(|other| other.name != task.name),
                "two tasks are named {}",
                task.name
            );
            assert!(
                task.name != CI_TASK && task.name != LIST_TASK,
                "{} is a built-in task",
                task.name
            );
            assert!(!task.steps.is_empty(), "task {} has no steps", task.name);
        }
    }

    #[test]
    fn each_task_reference_resolves() {
        for name in repo::CI.iter().chain(repo::LOCAL) {
            assert!(task(name).is_some(), "no task {name}");
        }
        for task in repo::TASKS {
            for step in task.steps {
                if let Step::Task(name) = step {
                    assert!(crate::task(name).is_some(), "{}: no task {name}", task.name);
                }
            }
        }
    }

    #[test]
    fn the_self_check_lints_and_tests_this_crate() {
        let steps: Vec<String> = task("self-check")
            .unwrap()
            .steps
            .iter()
            .map(crate::describe)
            .collect();
        let want: Vec<String> = crate::SELF_CHECK.iter().map(crate::describe).collect();
        assert_eq!(steps, want);
    }

    #[test]
    fn each_workflow_step_is_one_xtask_task() {
        let steps = run_steps();
        assert!(!steps.is_empty(), "no workflow has a run step");
        for (place, value) in steps {
            assert!(
                !value.starts_with('|') && !value.starts_with('>'),
                "{place}: a run step is one line: `cargo xtask <task>`"
            );
            let name = xtask_task(&value)
                .unwrap_or_else(|| panic!("{place}: `{value}` is not `cargo xtask <task>`"));
            assert!(
                name == CI_TASK || task(name).is_some(),
                "{place}: no task {name}"
            );
        }
    }

    #[test]
    fn each_task_runs_in_ci_or_is_local() {
        let used: Vec<String> = run_steps()
            .iter()
            .filter_map(|(_, value)| xtask_task(value).map(str::to_owned))
            .collect();
        for task in repo::TASKS {
            let in_ci = used.iter().any(|name| name == task.name);
            let local = repo::LOCAL.contains(&task.name);
            assert!(
                in_ci != local,
                "task {}: CI runs it: {in_ci}, in repo::LOCAL: {local}",
                task.name
            );
        }
    }

    #[test]
    fn the_cargo_alias_runs_this_crate() {
        let config = fs::read_string(repo_root().join(".cargo/config.toml")).unwrap();
        assert!(
            config
                .contains(r#"xtask = ["run", "--quiet", "--locked", "--package", "xtask", "--"]"#),
            "add the xtask alias to .cargo/config.toml"
        );
        let manifest = fs::read_string(repo_root().join("xtask/Cargo.toml")).unwrap();
        assert!(manifest.contains("publish = false"));
    }

    #[test]
    fn each_git_hook_runs_one_task() {
        for hook in files_in(&repo_root().join(".githooks")) {
            let text = fs::read_string(&hook).unwrap();
            let commands: Vec<&str> = text
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .collect();
            assert_eq!(commands.len(), 1, "{}: one command", hook.display());
            let name = commands[0].strip_prefix("exec cargo xtask ");
            assert!(
                name.is_some_and(|name| task(name.trim()).is_some()),
                "{}: want `exec cargo xtask <task>`",
                hook.display()
            );
        }
    }

    #[test]
    fn the_parsers_read_steps() {
        assert_eq!(
            run_value("      - run: cargo xtask fmt"),
            Some("cargo xtask fmt")
        );
        assert_eq!(
            run_value("        run: cargo xtask test"),
            Some("cargo xtask test")
        );
        assert_eq!(run_value("  runs-on: ubuntu-latest"), None);
        assert_eq!(xtask_task("cargo xtask clippy"), Some("clippy"));
        assert_eq!(xtask_task("\"cargo xtask e2e\""), Some("e2e"));
        assert_eq!(xtask_task("cargo test"), None);
        assert_eq!(xtask_task("cargo xtask"), None);
    }
}

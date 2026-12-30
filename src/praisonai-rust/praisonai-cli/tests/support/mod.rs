//! Runs the built binary, with a deadline so that a hang fails the test.

use std::process::{Output, Stdio};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};
use tokio::time::timeout;

pub const TEST_DEADLINE: Duration = Duration::from_secs(10);

/// A file of root certificates that has none. Reading the system's takes each
/// HTTP client 0.25 s on macOS, and the servers here speak plain HTTP.
const NO_CERTIFICATES: &str = if cfg!(windows) { "NUL" } else { "/dev/null" };

/// The binary with nothing inherited that changes what it does.
pub fn cli(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_praisonai-rust"));
    for name in [
        "PRAISONAI_JOBS_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "RUST_LOG",
        "SSL_CERT_DIR",
    ] {
        command.env_remove(name);
    }
    command
        .env("NO_PROXY", "127.0.0.1")
        .env("SSL_CERT_FILE", NO_CERTIFICATES)
        // Not the config files of whoever runs the tests.
        .env(
            "PRAISONAI_HOME",
            concat!(env!("CARGO_TARGET_TMPDIR"), "/no-such-folder"),
        )
        .current_dir(std::env::temp_dir())
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command
}

/// Wait for the program to end and collect what it wrote.
pub async fn finish(mut child: Child) -> Output {
    // A pipe the test has already taken away counts as empty.
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let result = timeout(TEST_DEADLINE, async {
        tokio::try_join!(
            child.wait(),
            async {
                match &mut stdout_pipe {
                    Some(pipe) => pipe.read_to_end(&mut stdout).await,
                    None => Ok(0),
                }
            },
            async {
                match &mut stderr_pipe {
                    Some(pipe) => pipe.read_to_end(&mut stderr).await,
                    None => Ok(0),
                }
            },
        )
    })
    .await;
    match result {
        Ok(done) => Output {
            status: done.unwrap().0,
            stdout,
            stderr,
        },
        Err(_) => {
            child.kill().await.expect("failed to terminate the CLI");
            panic!(
                "the CLI ran longer than {TEST_DEADLINE:?}; {} bytes on stdout",
                stdout.len()
            );
        }
    }
}

/// Run to the end with this input.
#[allow(dead_code)] // not used by every test binary
pub async fn finish_with_input(command: &mut Command, input: &[u8]) -> Output {
    let mut child = command.stdin(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    // A program that ends without reading everything is fine.
    let _ = stdin.write_all(input).await;
    drop(stdin);
    finish(child).await
}

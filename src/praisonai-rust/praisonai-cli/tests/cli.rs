//! Runs the built binary against a local model server.

mod support;

use std::process::Output;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use support::{cli, finish, finish_with_input};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Command;
use tokio::time::sleep;

const KEY: &str = "sk-very-secret-key";

/// An OpenAI-compatible server that answers `<model> heard: <last message>`.
///
/// Words in the message change what it does: `FAIL` is a rejected request,
/// `CUT` a truncated answer, `NUMBER` the answer `{"n": 5}`, `SLOW` a pause of 5 s before the last word, `LOST`
/// a connection that ends half a second after the first words.
struct Model {
    url: String,
    requests: Arc<Mutex<Vec<Value>>>,
    max_in_flight: Arc<AtomicUsize>,
}

impl Model {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&requests);
        let cur = Arc::clone(&in_flight);
        let peak = Arc::clone(&max_in_flight);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(answer(
                    stream,
                    Arc::clone(&seen),
                    Arc::clone(&cur),
                    Arc::clone(&peak),
                ));
            }
        });
        Self {
            url,
            requests,
            max_in_flight,
        }
    }

    fn cli(&self, args: &[&str]) -> Command {
        let mut command = cli(args);
        command
            .env("OPENAI_BASE_URL", &self.url)
            .env("OPENAI_API_KEY", KEY);
        command
    }

    async fn run(&self, args: &[&str]) -> Output {
        finish(self.cli(args).spawn().unwrap()).await
    }

    /// `(model, last message)` of every request, in order of arrival.
    fn requests(&self) -> Vec<(String, String)> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .map(|request| (text(&request["model"]), last_message(request)))
            .collect()
    }
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_string()
}

fn last_message(request: &Value) -> String {
    text(&request["messages"].as_array().unwrap().last().unwrap()["content"])
}

/// A client that goes away early is part of some tests, so errors end the reply.
async fn answer(
    mut stream: TcpStream,
    seen: Arc<Mutex<Vec<Value>>>,
    in_flight: Arc<AtomicUsize>,
    max_in_flight: Arc<AtomicUsize>,
) -> std::io::Result<()> {
    struct Active(Arc<AtomicUsize>);
    impl Drop for Active {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let current = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    max_in_flight.fetch_max(current, Ordering::SeqCst);
    let _active = Active(in_flight);

    let mut reader = BufReader::new(&mut stream);
    let mut length = 0;
    let mut key = Value::Null;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).await?;
        if let Some(value) = line.strip_prefix("authorization: Bearer ") {
            key = json!(value.trim());
        }
        if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            length = value.trim().parse().unwrap();
        }
        if line.trim().is_empty() {
            break;
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).await?;
    let mut request: Value = serde_json::from_slice(&body).unwrap();
    request["key"] = key;
    let message = last_message(&request);
    let reply = if message.contains("NUMBER") {
        r#"{"n": 5}"#.to_string()
    } else if message.contains("NOTHING") {
        " ".to_string()
    } else {
        format!("{} heard: {message}", text(&request["model"]))
    };
    let streamed = request["stream"] == json!(true);
    seen.lock().unwrap().push(request);

    if message.contains("PAUSE") {
        sleep(Duration::from_millis(80)).await;
    }

    if message.contains("FAIL") {
        let body = r#"{"error":{"message":"rejected"}}"#;
        let head = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        return stream.write_all((head + body).as_bytes()).await;
    }
    let reason = if message.contains("CUT") {
        "length"
    } else {
        "stop"
    };
    assert!(streamed, "the CLI should stream");
    stream
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
        )
        .await?;
    let (start, end) = reply.rsplit_once(' ').unwrap();
    for (piece, pause) in [
        (start, message.contains("SLOW")),
        (" ", false),
        (end, false),
    ] {
        let event = json!({"choices": [{"index": 0, "delta": {"content": piece}}]});
        stream
            .write_all(format!("data: {event}\n\n").as_bytes())
            .await?;
        if message.contains("LOST") {
            sleep(Duration::from_millis(500)).await;
            return Ok(());
        }
        if pause {
            sleep(Duration::from_secs(5)).await;
        }
    }
    let event = json!({
        "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33}
    });
    stream
        .write_all(format!("data: {event}\n\ndata: [DONE]\n\n").as_bytes())
        .await
}

fn out(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n")
}

fn err(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A workflow file that is removed with the value.
struct File(std::path::PathBuf);

impl File {
    fn new(content: &str) -> Self {
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let number = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = format!("praisonai-cli-test-{}-{number}.yaml", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, content).unwrap();
        Self(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[tokio::test]
async fn a_prompt_prints_only_the_answer_on_stdout() {
    let model = Model::start().await;
    for args in [
        &["--model", "m1", "prompt", "hello you"][..],
        &["prompt", "hello you", "-m", "m1"],
        &["hello", "you", "-m", "m1"],
        &["-m", "m1", "-v", "hello you"],
    ] {
        let output = model.run(args).await;
        assert!(output.status.success(), "{args:?}: {}", err(&output));
        assert_eq!(out(&output), "m1 heard: hello you\n", "{args:?}");
        let verbose = args.contains(&"-v");
        assert_eq!(err(&output).contains("22 completion tokens"), verbose);
        assert_eq!(err(&output).is_empty(), !verbose, "{}", err(&output));
        assert!(!err(&output).contains(KEY));
    }
}

#[tokio::test]
async fn logs_go_to_stderr_and_rust_log_decides_about_them() {
    let model = Model::start().await;
    let mut command = model.cli(&["hello"]);
    command.env("RUST_LOG", "trace");
    let output = finish(command.spawn().unwrap()).await;
    assert!(err(&output).contains("TRACE"), "{}", err(&output));
    assert!(!err(&output).contains('\u{1b}'), "colour codes in a pipe");
    assert!(!err(&output).contains(KEY));
    assert_eq!(out(&output), "gpt-6-luna heard: hello\n");
}

#[tokio::test]
async fn a_prompt_that_fails_exits_with_1() {
    let model = Model::start().await;
    let output = model.run(&["prompt", "FAIL"]).await;
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(out(&output), "");
    assert!(err(&output).contains("rejected"), "{}", err(&output));

    // Nothing to ask, no key, wrong option.
    let output = model.run(&["prompt", "  "]).await;
    assert_eq!(output.status.code(), Some(1));
    assert!(err(&output).contains("prompt is empty"));
    let output = finish(cli(&["hello"]).spawn().unwrap()).await;
    assert_eq!(output.status.code(), Some(1));
    assert!(err(&output).contains("OPENAI_API_KEY"));
    // The words before `prompt` would be lost.
    let output = model.run(&["explain", "-v", "prompt", "bye"]).await;
    assert_eq!(output.status.code(), Some(2));
    assert!(err(&output).contains("before the subcommand"));
    let output = model.run(&["--modle", "x", "hello"]).await;
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn a_cut_answer_warns_on_stderr() {
    let model = Model::start().await;
    let output = model.run(&["CUT"]).await;
    assert!(output.status.success());
    assert_eq!(out(&output), "gpt-6-luna heard: CUT\n");
    assert!(err(&output).contains("cut off at the token limit"));
}

#[tokio::test]
async fn no_answer_at_all_is_a_failure() {
    let model = Model::start().await;
    let output = model.run(&["CUT to NOTHING"]).await;
    assert_eq!(output.status.code(), Some(1));
    let told = err(&output);
    assert!(told.contains("used up its tokens"), "{told}");
    // A model that is done may say nothing, for example after a tool.
    assert!(model.run(&["NOTHING"]).await.status.success());
    let input = b"CUT to NOTHING\nlast\n";
    let output = finish_with_input(&mut model.cli(&["chat"]), input).await;
    assert_eq!(output.status.code(), Some(1));
    assert!(out(&output).ends_with("heard: last\n"), "{}", out(&output));
}

#[tokio::test]
async fn an_output_schema_gives_json_or_nothing_on_stdout() {
    let model = Model::start().await;
    let schema = json!({
        "type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"],
        "additionalProperties": false,
    });
    let file = File::new(&schema.to_string());
    for args in [
        &["--output-schema", file.path(), "NUMBER"][..],
        &["prompt", "NUMBER", "--output-schema", file.path()],
    ] {
        let output = model.run(args).await;
        assert!(output.status.success(), "{args:?}: {}", err(&output));
        assert_eq!(out(&output), "{\"n\": 5}\n");
    }
    let format = model.requests.lock().unwrap()[0]["response_format"].clone();
    assert_eq!(format["json_schema"]["schema"], schema);

    // A cut answer, one that never matches, and schemas that cannot work.
    let bad = File::new(r#"{"if": {}}"#);
    let broken = File::new("{");
    for (args, code, expected) in [
        (
            &["CUT NUMBER", "--output-schema", file.path()][..],
            1,
            "token limit",
        ),
        (&["hello", "--output-schema", file.path()], 1, "JSON"),
        (&["NUMBER", "--output-schema", bad.path()], 1, "/if"),
        (
            &["NUMBER", "--output-schema", broken.path()],
            1,
            broken.path(),
        ),
        (
            &["NUMBER", "--output-schema", "/no/such/file"],
            1,
            "/no/such/file",
        ),
        (
            &["chat", "--output-schema", file.path()],
            2,
            "single prompt",
        ),
        (&["--output-schema", file.path()], 2, "needs a prompt"),
    ] {
        let output = model.run(args).await;
        assert_eq!(
            output.status.code(),
            Some(code),
            "{args:?}: {}",
            err(&output)
        );
        assert_eq!(out(&output), "", "{args:?}");
        assert!(
            err(&output).contains(expected),
            "{args:?}: {}",
            err(&output)
        );
    }
}

#[tokio::test]
async fn model_options_reach_the_request() {
    let model = Model::start().await;
    let options = ["--reasoning-effort", "low", "--max-tokens", "77"];
    let file = File::new(TWO_AGENTS);
    for command in [
        &["hello"][..],
        &["prompt", "hello"],
        &["run", file.path()],
        &["chat"],
    ] {
        model.requests.lock().unwrap().clear();
        let args = [command, &options].concat();
        let output = finish_with_input(&mut model.cli(&args), b"hello\n").await;
        assert!(output.status.success(), "{args:?}: {}", err(&output));
        let requests = model.requests.lock().unwrap();
        assert!(!requests.is_empty(), "{args:?}");
        for request in requests.iter() {
            assert_eq!(request["reasoning_effort"], "low", "{args:?}");
            // OpenAI's reasoning models know the limit by its newer name.
            let limit = match text(&request["model"]).as_str() {
                "gpt-6-luna" => &request["max_completion_tokens"],
                _ => &request["max_tokens"],
            };
            assert_eq!(limit, 77, "{args:?}: {request}");
        }
    }

    // Without them nothing is added.
    model.requests.lock().unwrap().clear();
    assert!(model.run(&["hello", "--http2"]).await.status.success());
    let request = model.requests.lock().unwrap()[0].clone();
    for name in ["reasoning_effort", "max_tokens", "max_completion_tokens"] {
        assert!(request.get(name).is_none(), "{name}: {request}");
    }

    for options in [
        &["--model", "gpt-4o"][..],
        &["-m", "gpt-4o"][..],
        &options[..2],
        &options[2..],
        &["--http2"][..],
    ] {
        let output = model.run(&[&["jobs", "list"], options].concat()).await;
        assert_eq!(output.status.code(), Some(2), "{options:?}");
        assert!(
            err(&output).contains("do not work with jobs"),
            "{}",
            err(&output)
        );
    }
    assert_eq!(
        model
            .run(&["hello", "--max-tokens", "0"])
            .await
            .status
            .code(),
        Some(2)
    );
}

#[tokio::test]
async fn the_config_file_names_the_model_and_the_server() {
    let model = Model::start().await;
    let folder = |name: &str, file: &str, content: &str| {
        let name = format!("praisonai-cli-config-{}-{name}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        let path = folder.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
        folder
    };
    let run = |home: &std::path::Path, project: &std::path::Path, args: &[&str]| {
        let mut command = model.cli(args);
        command.env("PRAISONAI_HOME", home).current_dir(project);
        finish(command.spawn().unwrap())
    };
    let empty = folder("empty", "note.txt", "");

    // The option, then the workflow file, then the config file.
    let home = folder(
        "model",
        "config.toml",
        "[defaults]\nmodel = \"from-file\"\n",
    );
    let output = run(&home, &empty, &["hello"]).await;
    assert_eq!(out(&output), "from-file heard: hello\n", "{}", err(&output));
    let output = run(&home, &empty, &["hello", "-v"]).await;
    assert!(err(&output).contains("\"from-file\" comes from the config file"));
    let output = run(&home, &empty, &["hello", "-m", "option"]).await;
    assert_eq!(out(&output), "option heard: hello\n");
    model.requests.lock().unwrap().clear();
    let file = File::new(TWO_AGENTS);
    assert!(run(&home, &empty, &["run", file.path()])
        .await
        .status
        .success());
    let models: Vec<_> = model.requests().into_iter().map(|(name, _)| name).collect();
    assert_eq!(models, ["from-file", "big"]);

    // The server of the file goes before that of the environment, as in Python.
    let other = Model::start().await;
    let content = format!(
        "[defaults]\nbase_url = \"{}\"\napi_key = \"k\"\n",
        other.url
    );
    let server = folder("server", "config.toml", &content);
    assert!(run(&server, &empty, &["hello"]).await.status.success());
    assert_eq!(
        other.requests(),
        [("gpt-6-luna".to_string(), "hello".to_string())]
    );
    // It is for every model, also one that is chosen for a single command.
    let output = run(&server, &empty, &["hello", "-m", "anthropic/claude-x"]).await;
    assert_eq!(out(&output), "anthropic/claude-x heard: hello\n");

    // An empty key means none, not the one of the environment.
    let without = content.replace("\"k\"", "\"\"");
    let keyless = folder("keyless", "config.toml", &without);
    assert!(run(&keyless, &empty, &["hello"]).await.status.success());
    let keys: Vec<_> = (other.requests.lock().unwrap().drain(..))
        .map(|request| request["key"].clone())
        .collect();
    assert_eq!(keys, [json!("k"), json!("k"), Value::Null]);

    // Nobody says which server a key alone is for.
    let alone = folder("alone", "config.toml", "[defaults]\napi_key = \"k\"\n");
    let output = run(&alone, &empty, &["hello"]).await;
    assert!(output.status.success());
    assert!(err(&output).contains("no base_url"), "{}", err(&output));
    let last = model.requests.lock().unwrap().pop().unwrap();
    assert_eq!(last["key"], KEY, "{last}");

    // A project can choose the model, but not where the key goes.
    let project = folder(
        "project",
        ".praisonai/config.toml",
        &format!("{content}model = \"p\"\n"),
    );
    let output = run(&home, &project, &["hello"]).await;
    assert_eq!(out(&output), "p heard: hello\n");
    assert!(
        err(&output).contains("ignoring defaults.base_url"),
        "{}",
        err(&output)
    );
    assert!(other.requests().is_empty());

    // A file that cannot be read is an error that names it. `jobs` does not read it.
    let broken = folder("broken", "config.toml", "[defaults\n");
    let output = run(&broken, &empty, &["hello"]).await;
    assert_eq!(output.status.code(), Some(1));
    assert!(err(&output).contains("config.toml"), "{}", err(&output));
    let jobs = ["jobs", "--base-url", "http://127.0.0.1:9", "list"];
    let output = run(&broken, &empty, &jobs).await;
    assert!(!err(&output).contains("config.toml"), "{}", err(&output));

    for folder in [empty, home, server, keyless, alone, project, broken] {
        std::fs::remove_dir_all(folder).unwrap();
    }
}

#[tokio::test]
async fn images_go_along_with_a_single_prompt() {
    let model = Model::start().await;
    // The type comes from the content, not from the name.
    let picture = File::new("GIF89a");
    let web = "https://example.com/a.png";
    for args in [
        &["--image", picture.path(), "--image", web, "What is this?"][..],
        &[
            "prompt",
            "What is this?",
            "--image",
            picture.path(),
            "--image",
            web,
        ],
    ] {
        let output = model.run(args).await;
        assert!(output.status.success(), "{args:?}: {}", err(&output));
        let request = model.requests.lock().unwrap().pop().unwrap();
        assert_eq!(
            request["messages"][1]["content"],
            json!([
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/gif;base64,R0lGODlh"}},
                {"type": "image_url", "image_url": {"url": web}},
            ])
        );
    }

    let other = File::new("root:x:0:0");
    for (args, code, expected) in [
        (&["Hi", "--image", other.path()][..], 1, "is not a PNG"),
        (&["Hi", "--image", "/no/such/file"], 1, "/no/such/file"),
        (&["chat", "--image", web], 2, "single prompt"),
        (&["--image", web], 2, "--image needs a prompt"),
    ] {
        let output = model.run(args).await;
        assert_eq!(output.status.code(), Some(code), "{args:?}");
        assert!(err(&output).contains(expected), "{}", err(&output));
    }
    assert!(model.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn an_answer_is_shown_while_it_arrives() {
    let model = Model::start().await;
    let mut child = model.cli(&["SLOW answer"]).spawn().unwrap();
    let mut start = [0; 16];
    let stdout = child.stdout.as_mut().unwrap();
    tokio::time::timeout(Duration::from_secs(4), stdout.read_exact(&mut start))
        .await
        .expect("nothing was shown before the answer was complete")
        .unwrap();
    assert_eq!(&start, b"gpt-6-luna heard");
}

#[tokio::test]
async fn a_closed_stdout_ends_the_command_quietly() {
    let model = Model::start().await;
    for args in [&["hello"][..], &["chat"], &["--help"], &[]] {
        let mut child = model
            .cli(args)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        // As `| head -0` does. The input comes later, so chat meets it too.
        drop(child.stdout.take());
        let _ = child.stdin.take().unwrap().write_all(b"hello\n").await;
        let output = finish(child).await;
        assert!(output.status.success(), "{args:?}: {:?}", output.status);
        assert_eq!(err(&output), "", "{args:?}");
    }
}

#[tokio::test]
async fn a_closed_stdout_does_not_hide_a_failure() {
    let model = Model::start().await;
    // The run fails after its reader has left in the middle of a line.
    let mut child = model.cli(&["LOST answer"]).spawn().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    stdout.read_exact(&mut [0; 5]).await.unwrap();
    drop(stdout);
    let output = finish(child).await;
    assert_eq!(output.status.code(), Some(1), "{}", err(&output));
    assert!(err(&output).starts_with("Error: "), "{}", err(&output));

    // A line of a chat failed before the closed stdout was noticed.
    let mut command = model.cli(&["chat"]);
    let mut child = command.stdin(std::process::Stdio::piped()).spawn().unwrap();
    drop(child.stdout.take());
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"\xff\nhello\n").await.unwrap();
    drop(stdin);
    let output = finish(child).await;
    assert_eq!(output.status.code(), Some(1), "{}", err(&output));
    assert!(err(&output).contains("1 line(s)"), "{}", err(&output));
}

#[tokio::test]
async fn chat_ends_with_its_input() {
    let model = Model::start().await;
    let output = model.run(&["chat"]).await;
    assert!(output.status.success());
    assert_eq!((out(&output), err(&output)), (String::new(), String::new()));

    // The last line needs no line break, and blank lines are not sent.
    let output = finish_with_input(&mut model.cli(&["chat"]), b"\n  \r\none\n\ntwo").await;
    assert!(output.status.success());
    assert_eq!(
        out(&output),
        "gpt-6-luna heard: one\ngpt-6-luna heard: two\n"
    );
}

#[tokio::test]
async fn chat_remembers_clears_and_exits() {
    let model = Model::start().await;
    for word in ["exit", "quit", "/exit", "/quit"] {
        let input = format!("one\ntwo\n/help\n/clear\nthree\n{word}\nnever\n");
        let output =
            finish_with_input(&mut model.cli(&["chat", "-m", "m"]), input.as_bytes()).await;
        assert!(output.status.success());
        assert_eq!(out(&output), "m heard: one\nm heard: two\nm heard: three\n");
    }
    let lengths: Vec<_> = model.requests.lock().unwrap()[..3]
        .iter()
        .map(|request| request["messages"].as_array().unwrap().len())
        .collect();
    // System message and question; plus one turn; nothing after /clear.
    assert_eq!(lengths, [2, 4, 2]);
}

#[tokio::test]
async fn a_failed_turn_does_not_end_the_chat() {
    let model = Model::start().await;
    let output = finish_with_input(&mut model.cli(&["chat"]), b"\xff\xfe\nFAIL\nlast\n").await;
    assert_eq!(out(&output), "gpt-6-luna heard: last\n");
    assert!(err(&output).contains("not valid UTF-8"), "{}", err(&output));
    assert!(err(&output).contains("rejected"), "{}", err(&output));
    // A script must be able to tell that something is missing.
    assert_eq!(output.status.code(), Some(1));
}

#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_ends_a_chat_without_a_terminal() {
    let model = Model::start().await;
    let mut child = model
        .cli(&["chat"])
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Kept open: the program must not wait for more input to end.
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"SLOW answer\n").await.unwrap();
    while model.requests().is_empty() {
        sleep(Duration::from_millis(20)).await;
    }
    interrupted(child).await;
}

/// Send Ctrl-C, which has to end the program soon.
#[cfg(unix)]
async fn interrupted(child: tokio::process::Child) {
    let pid = child.id().unwrap().to_string();
    let killed = Command::new("kill").args(["-INT", &pid]).status().await;
    assert!(killed.unwrap().success());
    let started = std::time::Instant::now();
    let output = finish(child).await;
    assert_eq!(output.status.code(), Some(130), "{}", err(&output));
    assert!(started.elapsed() < Duration::from_secs(3));
}

/// The readers keep their pipes open but stop reading, like a paused pager.
#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_ends_a_chat_whose_output_is_stuck() {
    let model = Model::start().await;
    // Both are more than a pipe holds: a long answer, and many error messages.
    let question = [b"x ".repeat(200_000), b"\n".to_vec()].concat();
    for (input, on_stdout) in [(question, true), (b"\xff\n".repeat(20_000), false)] {
        let mut child = model
            .cli(&["chat"])
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        // Kept open, and in the background: the program may not read it all.
        let writing = tokio::spawn(async move {
            let _ = stdin.write_all(&input).await;
            std::future::pending::<()>().await;
        });
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let first = if on_stdout {
            stdout.read_u8().await
        } else {
            stderr.read_u8().await
        };
        first.unwrap();
        // Enough to fill the pipe.
        sleep(Duration::from_millis(500)).await;
        interrupted(child).await;
        writing.abort();
    }
}

const TWO_AGENTS: &str = "
agents:
  - name: writer
    role: Content writer
    instructions: Write clearly.
  - name: researcher
    model: big
";

#[tokio::test]
async fn steps_run_in_order_with_their_agent_and_the_previous_output() {
    let model = Model::start().await;
    for (steps, step, action) in [("steps", "name", "action"), ("workflow", "step", "task")] {
        let file = File::new(&format!(
            "{TWO_AGENTS}
{steps}:
  - {step}: research
    agent: researcher
    {action}: Find facts
  - agent: writer
    {action}: Write it
"
        ));
        model.requests.lock().unwrap().clear();
        let output = model.run(&["run", file.path(), "-m", "small"]).await;
        assert!(output.status.success(), "{}", err(&output));

        let second = "Write it\n\nPrevious output:\nbig heard: Find facts";
        assert_eq!(
            model.requests(),
            [
                ("big".to_string(), "Find facts".to_string()),
                ("small".to_string(), second.to_string()),
            ]
        );
        assert_eq!(out(&output), format!("small heard: {second}\n"));
        assert_eq!(err(&output), "");
        let system = text(&model.requests.lock().unwrap()[1]["messages"][0]["content"]);
        assert!(system.contains("Content writer") && system.contains("Write clearly."));
    }
}

#[tokio::test]
async fn a_failed_step_ends_the_workflow() {
    let model = Model::start().await;
    let file = File::new(&format!(
        "{TWO_AGENTS}
steps:
  - {{agent: researcher, action: FAIL}}
  - {{agent: writer, action: never}}
"
    ));
    let output = model.run(&["run", file.path()]).await;
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(out(&output), "");
    assert!(
        err(&output).contains("step 1 (researcher) failed"),
        "{}",
        err(&output)
    );
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn parallel_steps_are_independent_and_a_failure_is_not_hidden() {
    let model = Model::start().await;
    let file = File::new(&format!(
        "process: parallel
{TWO_AGENTS}
steps:
  - {{agent: researcher, action: FAIL}}
  - {{agent: writer, action: Write it}}
"
    ));
    let output = model.run(&["run", file.path()]).await;
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(out(&output), "## writer\ngpt-6-luna heard: Write it\n\n");
    assert!(
        err(&output).contains("step 1 (researcher) failed"),
        "{}",
        err(&output)
    );
}

#[tokio::test]
async fn agents_without_steps_each_run_once() {
    let model = Model::start().await;
    let file = File::new(TWO_AGENTS);
    let output = model.run(&["run", file.path()]).await;
    assert!(output.status.success(), "{}", err(&output));
    let models: Vec<_> = model
        .requests()
        .into_iter()
        .map(|(model, _)| model)
        .collect();
    assert_eq!(models, ["gpt-6-luna", "big"]);
}

#[tokio::test]
async fn a_wrong_workflow_file_is_rejected_before_any_model_call() {
    let model = Model::start().await;
    let step = "steps: [{agent: writer, action: go}]";
    for (content, expected) in [
        (String::new(), "the file is empty"),
        ("# nothing\n---\n".to_string(), "the file is empty"),
        ("name: x".to_string(), "missing field `agents`"),
        ("agents: []".to_string(), "`agents` is empty"),
        (format!("process: paralell\n{TWO_AGENTS}"), "`paralell`"),
        (format!("process: paralell\n{TWO_AGENTS}"), "line 1"),
        (
            format!("process: hierarchical\n{TWO_AGENTS}"),
            "not supported",
        ),
        (format!("{TWO_AGENTS}\nstep: []"), "unknown field `step`"),
        (format!("agents: [{{name: a, goal: b}}]\n{step}"), "`goal`"),
        (
            format!("{TWO_AGENTS}\nsteps: [{{agent: writer}}]"),
            "`action`",
        ),
        (
            format!("{TWO_AGENTS}\nsteps: [{{agent: editor, action: go}}]"),
            "no agent \"editor\"",
        ),
        (
            format!("{TWO_AGENTS}{step}\nworkflow: []"),
            "duplicate field",
        ),
        (
            "agents: [{name: a}, {name: a}]".to_string(),
            "defined twice",
        ),
        ("agents: [{name: ' '}]".to_string(), "`name` is blank"),
        ("agents: [{name: a, model: ''}]".to_string(), "model name"),
        (
            "agents: [{name: a, tools: [web]}]".to_string(),
            "tools [\"web\"]",
        ),
    ] {
        let file = File::new(&content);
        let output = model.run(&["run", file.path()]).await;
        assert_eq!(output.status.code(), Some(1), "{content}");
        assert!(
            err(&output).contains(expected),
            "{expected}: {}",
            err(&output)
        );
        assert_eq!(out(&output), "");
    }
    let output = model.run(&["run", "no-such-file.yaml"]).await;
    assert_eq!(output.status.code(), Some(1));
    assert!(err(&output).contains("no-such-file.yaml"));
    assert!(model.requests().is_empty());
}

#[tokio::test]
async fn the_documented_workflow_files_run() {
    let model = Model::start().await;
    let example = include_str!("../../examples/workflow.yaml");
    // Git may check the file out with CRLF.
    let guide = include_str!("../../AGENTS.md").replace("\r\n", "\n");
    let guide = guide
        .split("```yaml\n# agents.yaml\n")
        .nth(1)
        .and_then(|rest| rest.split("```").next())
        .expect("AGENTS.md documents the workflow format");
    for content in [example, guide] {
        let file = File::new(content);
        let output = model.run(&["run", file.path()]).await;
        assert!(output.status.success(), "{}", err(&output));
    }
}

#[tokio::test]
async fn agents_map_syntax_runs_in_declaration_order() {
    let model = Model::start().await;
    let file = File::new(
        "name: map-workflow
agents:
  researcher:
    role: Researcher
    model: big
  writer:
    role: Writer
    instructions: Keep it short.
steps:
  - agent: researcher
    action: Gather facts
  - agent: writer
    action: Summarize
",
    );
    let output = model.run(&["run", file.path()]).await;
    assert!(output.status.success(), "{}", err(&output));
    let requests = model.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].0, "big");
    assert_eq!(requests[1].0, "gpt-6-luna");
    assert!(requests[1].1.contains("Previous output:"));
}

#[tokio::test]
async fn hierarchical_workflow_with_manager_runs_and_validates_early() {
    let model = Model::start().await;
    // Valid hierarchical workflow with explicit manager runs through AgentTeam.
    let valid = File::new(
        "process: hierarchical
manager: lead
agents:
  lead:
    role: Team Lead
  worker:
    role: Specialist
steps:
  - agent: lead
    action: Deliver the final report
",
    );
    let output = model.run(&["run", valid.path()]).await;
    assert!(output.status.success(), "{}", err(&output));
    assert!(
        out(&output).contains("Deliver the final report"),
        "{}",
        out(&output)
    );

    // Invalid manager configurations fail before any model call.
    let before = model.requests().len();
    for (content, expected) in [
        (
            "process: sequential\nmanager: lead\nagents: [{name: lead}]",
            "only be set with `process: hierarchical`",
        ),
        (
            "process: hierarchical\nmanager: ghost\nagents: [{name: worker}]",
            "no manager agent \"ghost\"",
        ),
        (
            "process: hierarchical\nmanager: ghost\nagents:\n  worker: {}\nsteps:\n  - agent: ghost\n    action: go",
            "no manager agent \"ghost\"",
        ),
        (
            "process: hierarchical\nmanager: lead\nagents: [{name: lead}]",
            "at least one worker agent",
        ),
        (
            "process: hierarchical\nmanager: lead\nagents:\n  lead: {}\n  Worker: {}\n  worker: {}",
            "two agents are named",
        ),
        (
            "agents: {}",
            "`agents` is empty",
        ),
        (
            "agents:\n  a: { role: one }\n  a: { role: two }",
            "defined twice",
        ),
        (
            "agents:\n  a:\n    name: b",
            "conflicting `name: \"b\"`",
        ),
        (
            "agents:\n  \" \": {}",
            "`name` is blank",
        ),
    ] {
        let file = File::new(content);
        let output = model.run(&["run", file.path()]).await;
        assert_eq!(output.status.code(), Some(1), "{content}");
        assert!(err(&output).contains(expected), "{expected}: {}", err(&output));
    }
    assert_eq!(model.requests().len(), before);

    // 1-step targeting a worker preserves the worker name; unnamed multi-step
    // avoids duplicating `(agent) (agent)`; >52-char, punctuation, and non-ASCII
    // worker names succeed via `handoff::agent_tool_name` without collisions.
    let worker_step = File::new(
        "process: hierarchical
manager: lead
agents:
  lead:
    role: Lead
  worker:
    role: Specialist
steps:
  - agent: worker
    action: Audit auth.rs
",
    );
    let output = model.run(&["run", worker_step.path()]).await;
    assert!(output.status.success(), "{}", err(&output));
    let reqs = model.requests();
    let prompt = &reqs.last().unwrap().1;
    assert!(prompt.contains("You manage a team."), "{prompt}");
    assert!(prompt.contains("Delegate to worker: Audit auth.rs"), "{prompt}");

    let long_name = "a".repeat(53);
    let multi_and_tricky = File::new(&format!(
        "process: hierarchical
manager: lead
agents:
  lead: null
  {long_name}: {{}}
  a.b: {{}}
  a_b: {{}}
  日本語: {{}}
  한국어: {{}}
steps:
  - agent: lead
    action: Gather data
  - agent: a.b
    action: Analyze data
"
    ));
    let output = model.run(&["run", multi_and_tricky.path()]).await;
    assert!(output.status.success(), "{}", err(&output));
    let reqs = model.requests();
    let prompt = &reqs.last().unwrap().1;
    assert!(prompt.contains("- step 1 (lead): Gather data"), "{prompt}");
    assert!(!prompt.contains("(lead) (lead)"), "{prompt}");
    assert!(prompt.contains("- step 2 (a.b): Analyze data"), "{prompt}");
    let raw = model.requests.lock().unwrap();
    let tools = raw.last().unwrap()["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 5);
    assert!(tools
        .iter()
        .all(|t| t["function"]["name"].as_str().unwrap().len() <= 64));
}

#[tokio::test]
async fn hierarchical_workflow_delegates_to_worker_tool_end_to_end() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_server = Arc::clone(&seen);
    tokio::spawn(async move {
        let mut turn = 0usize;
        while let Ok((mut stream, _)) = listener.accept().await {
            turn += 1;
            let current = turn;
            let seen_conn = Arc::clone(&seen_server);
            tokio::spawn(async move {
                let mut reader = BufReader::new(&mut stream);
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap() == 0 {
                        return;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                    if line.trim().is_empty() {
                        break;
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).await.unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap();
                seen_conn.lock().unwrap().push(req.clone());
                let streamed = req["stream"] == json!(true);
                if current == 1 {
                    // Manager turn 1 (streamed): delegate to worker.
                    assert!(streamed);
                    let chunk1 = json!({
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "delegate_to_worker",
                                        "arguments": "{\"task\":\"compute 2+2\"}"
                                    }
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    });
                    let chunk2 = json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]});
                    let sse = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                         data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n"
                    );
                    let _ = stream.write_all(sse.as_bytes()).await;
                } else if !streamed {
                    // Worker execution (non-streamed via HandoffTool).
                    let resp = json!({
                        "choices": [{
                            "message": {"role": "assistant", "content": "WORKER_FOUR"},
                            "finish_reason": "stop"
                        }]
                    })
                    .to_string();
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp.len(),
                        resp
                    );
                    let _ = stream.write_all(http.as_bytes()).await;
                } else {
                    // Manager turn 2 (streamed): synthesize worker result.
                    let chunk1 = json!({"choices": [{"delta": {"content": "FINAL: WORKER_FOUR"}, "finish_reason": Value::Null}]});
                    let chunk2 = json!({"choices": [{"delta": {}, "finish_reason": "stop"}]});
                    let sse = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                         data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n"
                    );
                    let _ = stream.write_all(sse.as_bytes()).await;
                }
            });
        }
    });

    let file = File::new(
        "process: hierarchical
manager: lead
agents:
  lead:
    role: Team Lead
  worker:
    role: Calculator
steps:
  - agent: lead
    action: Compute 2+2
",
    );
    let mut cmd = cli(&["run", file.path()]);
    cmd.env("OPENAI_BASE_URL", &url).env("OPENAI_API_KEY", KEY);
    let output = finish(cmd.spawn().unwrap()).await;
    assert!(output.status.success(), "{}", err(&output));
    assert_eq!(out(&output).trim(), "FINAL: WORKER_FOUR");

    let calls = seen.lock().unwrap();
    assert_eq!(calls.len(), 3);
    // Manager saw delegate_to_worker with HandoffTool's `task` parameter.
    let tool = &calls[0]["tools"][0]["function"];
    assert_eq!(tool["name"], "delegate_to_worker");
    assert!(tool["parameters"]["properties"].get("task").is_some());
    // Worker received the delegated task.
    assert_eq!(last_message(&calls[1]), "compute 2+2");
    // Manager received the worker's output in the tool message.
    assert!(calls[2]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["role"] == "tool" && text(&m["content"]).contains("WORKER_FOUR")));
}

#[tokio::test]
async fn chat_session_persists_clears_and_rejects_blank_id() {
    let model = Model::start().await;

    // Blank --session fails fast with exit code 2 before any model call.
    for bad in ["", "   "] {
        let output = model.run(&["chat", "--session", bad]).await;
        assert_eq!(output.status.code(), Some(2), "{bad:?}: {}", err(&output));
        assert!(err(&output).contains("--session"), "{}", err(&output));
    }
    assert!(model.requests().is_empty());

    let home = std::env::temp_dir().join(format!("praisonai-cli-sess-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);

    // Run 1: send a message and exit.
    let mut cmd1 = model.cli(&["chat", "--session", "demo"]);
    cmd1.env("PRAISONAI_HOME", &home);
    let out1 = finish_with_input(&mut cmd1, b"Remember violet\nexit\n").await;
    assert!(out1.status.success(), "{}", err(&out1));

    // Run 2: separate invocation restores history from PRAISONAI_HOME/sessions.
    let mut cmd2 = model.cli(&["chat", "--session", "demo"]);
    cmd2.env("PRAISONAI_HOME", &home);
    let out2 = finish_with_input(&mut cmd2, b"What color?\n/clear\nexit\n").await;
    assert!(out2.status.success(), "{}", err(&out2));
    {
        let reqs = model.requests.lock().unwrap();
        let messages = reqs[1]["messages"].as_array().unwrap();
        assert!(
            messages.iter().any(|m| text(&m["content"]).contains("Remember violet")),
            "{messages:?}"
        );
    }

    // Run 3: after /clear, persisted history is empty.
    let mut cmd3 = model.cli(&["chat", "--session", "demo"]);
    cmd3.env("PRAISONAI_HOME", &home);
    let out3 = finish_with_input(&mut cmd3, b"Fresh start\nexit\n").await;
    assert!(out3.status.success(), "{}", err(&out3));
    {
        let reqs = model.requests.lock().unwrap();
        let messages = reqs[2]["messages"].as_array().unwrap();
        assert!(
            !messages.iter().any(|m| text(&m["content"]).contains("Remember violet")),
            "{messages:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&home);
}

#[tokio::test]
async fn parallel_steps_cap_concurrency_at_five_and_preserve_order() {
    let model = Model::start().await;
    let mut yaml = String::from("process: parallel\nagents:\n");
    for i in 1..=8 {
        yaml.push_str(&format!("  - name: a{i}\n"));
    }
    yaml.push_str("steps:\n");
    for i in 1..=8 {
        yaml.push_str(&format!("  - {{agent: a{i}, action: \"PAUSE step-{i}\"}}\n"));
    }
    let file = File::new(&yaml);
    let output = model.run(&["run", file.path()]).await;
    assert!(output.status.success(), "{}", err(&output));

    let peak = model.max_in_flight.load(Ordering::SeqCst);
    assert!(
        (2..=5).contains(&peak),
        "expected bounded parallel concurrency in 2..=5, observed {peak}"
    );

    let expected: String = (1..=8)
        .map(|i| format!("## a{i}\ngpt-6-luna heard: PAUSE step-{i}\n\n"))
        .collect();
    assert_eq!(out(&output), expected);
}

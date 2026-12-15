//! Runs one workload against the mock LLM server and writes JSON to --out.
//! Mirrors ../../worker.py so numbers line up with the Python targets.
use praisonai::Agent;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Instant;

const INSTRUCTIONS: &str = "You are a concise assistant.";
const PROMPT: &str = "What is the capital of France?";

fn proc_status(key: &str) -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<f64>().ok())
        .map(|kb| kb / 1024.0)
}

fn cpu_seconds() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rest = s.rsplit(')').next()?;
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks = f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?;
    Some(ticks / 100.0)
}

fn stats(mut v: Vec<f64>) -> Value {
    if v.is_empty() {
        return json!({"n": 0});
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| {
        let k = (v.len() - 1) as f64 * p;
        let (lo, hi) = (k.floor() as usize, (k.floor() as usize + 1).min(v.len() - 1));
        v[lo] + (v[hi] - v[lo]) * (k - lo as f64)
    };
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    json!({"n": v.len(), "median": pct(0.5), "p95": pct(0.95), "p99": pct(0.99), "min": v[0],
           "max": v[v.len() - 1], "mean": mean})
}

fn mk(base: &str, i: usize) -> Agent {
    Agent::new()
        .name(format!("agent{i}"))
        .instructions(INSTRUCTIONS)
        .model("gpt-4o-mini")
        .base_url(base)
        .api_key("sk-bench-0000000000000000000000000000000000000000")
        .build()
        .expect("agent build")
}

async fn requests(root: &str) -> f64 {
    // tiny HTTP GET without extra deps: use std TcpStream
    use std::io::{Read, Write};
    let addr = root.trim_start_matches("http://");
    let mut s = std::net::TcpStream::connect(addr).expect("mock");
    write!(s, "GET /stats HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();
    let body = buf.split("\r\n\r\n").nth(1).unwrap_or("{}");
    serde_json::from_str::<Value>(body).ok().and_then(|v| v["requests"].as_f64()).unwrap_or(0.0)
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut opt: HashMap<String, String> = HashMap::new();
    let mut params: HashMap<String, String> = HashMap::new();
    let mut i = 1;
    while i < args.len() {
        let k = args[i].trim_start_matches("--").to_string();
        let v = args.get(i + 1).cloned().unwrap_or_default();
        if k == "param" {
            if let Some((a, b)) = v.split_once('=') {
                params.insert(a.into(), b.into());
            }
        } else {
            opt.insert(k, v);
        }
        i += 2;
    }
    let base = opt.get("base-url").cloned().expect("--base-url");
    let root = base.trim_end_matches("/v1").to_string();
    let workload = opt.get("workload").cloned().unwrap_or_default();
    let p = |k: &str, d: usize| params.get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let t_start = Instant::now();
    let mut out = json!({"workload": workload, "status": "ok"});
    match workload.as_str() {
        "cold" => {
            let _a = mk(&base, 0);
            std::process::exit(0);
        }
        "init" => {
            let t = Instant::now();
            let first = mk(&base, 0);
            let cold = t.elapsed().as_secs_f64() * 1e3;
            let mut warm = vec![];
            let mut keep = vec![first];
            for i in 0..p("n", 200) {
                let t = Instant::now();
                keep.push(mk(&base, i + 1));
                warm.push(t.elapsed().as_secs_f64() * 1e3);
            }
            out["cold_init_ms"] = json!(cold);
            out["warm_init_ms"] = stats(warm);
            out["rss_mib_after"] = json!(proc_status("VmRSS:"));
        }
        "first_task" => {
            let a = mk(&base, 0);
            let t = Instant::now();
            let r = a.chat(PROMPT).await;
            out["first_task_ms"] = json!(t.elapsed().as_secs_f64() * 1e3);
            out["ready_to_done_ms_since_interpreter_start"] = json!(t_start.elapsed().as_secs_f64() * 1e3);
            out["success"] = json!(r.map(|s| s.contains("Hello world")).unwrap_or(false));
        }
        "single" => {
            let (warm, n) = (p("warmup", 10), p("n", 100));
            for i in 0..warm {
                mk(&base, i).chat(PROMPT).await.ok();
            }
            let agent = mk(&base, 0);
            let rss_warm = proc_status("VmRSS:");
            let r0 = requests(&root).await;
            let c0 = cpu_seconds();
            let w0 = Instant::now();
            let (mut lat, mut ok) = (vec![], 0);
            for _ in 0..n {
                // independent task, like the Python adapters' clear_history() inside the timed task
                let t = Instant::now();
                agent.clear_memory().await.ok();
                let r = agent.chat(PROMPT).await;
                if r.map(|s| s.contains("Hello world")).unwrap_or(false) {
                    ok += 1;
                }
                lat.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let wall = w0.elapsed().as_secs_f64();
            let cpu = match (c0, cpu_seconds()) { (Some(a), Some(b)) => Some(b - a), _ => None };
            out["task_ms"] = stats(lat);
            out["tasks"] = json!(n);
            out["success"] = json!(ok);
            out["failures"] = json!(n - ok);
            out["requests_per_task"] = json!((requests(&root).await - r0) / n as f64);
            out["cpu_s_per_task"] = json!(cpu.map(|c| c / n as f64));
            out["cpu_util_pct_of_one_core"] = json!(cpu.map(|c| 100.0 * c / wall));
            out["memory_after_warmup"] = json!({"rss_mib": rss_warm});
            out["peak_rss_kernel_mib"] = json!(proc_status("VmHWM:"));
            out["note"] = json!("the same agent is reused; memory is cleared before each task");
        }
        "history" => {
            let (turns, bucket) = (p("turns", 200), p("bucket", 40));
            let a = mk(&base, 0);
            let mut lat = vec![];
            for i in 0..turns {
                let t = Instant::now();
                a.chat(&format!("Message {i}: {PROMPT}")).await.ok();
                lat.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let mut b = vec![];
            for s in (0..turns).step_by(bucket) {
                let chunk: Vec<f64> = lat[s..(s + bucket).min(turns)].to_vec();
                let med = stats(chunk.clone())["median"].as_f64().unwrap_or(0.0);
                b.push(json!({"turns": format!("{}-{}", s, s + chunk.len() - 1),
                              "history_messages_at_start": 2 * s, "median_ms": med}));
            }
            out["buckets"] = json!(b);
        }
        "concurrent" => {
            let levels: Vec<usize> = params.get("levels").map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
                .unwrap_or(vec![1, 4, 16, 32]);
            let per_slot = p("per_slot", 25);
            let min_tasks = p("min_tasks", 100);
            let mut res = vec![];
            for c in levels {
                let agents: Vec<Agent> = (0..c).map(|i| mk(&base, i)).collect();
                futures::future::join_all(agents.iter().map(|a| a.chat(PROMPT))).await;
                let total = (c * per_slot).max(min_tasks);
                let per = total / c;
                let c0 = cpu_seconds();
                let w0 = Instant::now();
                let futs = agents.iter().map(|a| async move {
                    let mut lat = vec![];
                    let mut fails = 0;
                    for _ in 0..per {
                        let t = Instant::now();
                        if !a.chat(PROMPT).await.map(|s| s.contains("Hello world")).unwrap_or(false) {
                            fails += 1;
                        }
                        lat.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    (lat, fails)
                });
                let parts = futures::future::join_all(futs).await;
                let wall = w0.elapsed().as_secs_f64();
                let cpu = match (c0, cpu_seconds()) { (Some(a), Some(b)) => Some(b - a), _ => None };
                let fails: usize = parts.iter().map(|p| p.1).sum();
                let lat: Vec<f64> = parts.into_iter().flat_map(|p| p.0).collect();
                let done = per * c;
                res.push(json!({"concurrency": c, "tasks": done, "failures": fails,
                                "tasks_per_s": (done - fails) as f64 / wall, "latency_ms": stats(lat),
                                "cpu_s_per_task": cpu.map(|x| x / done as f64),
                                "cpu_util_pct_of_one_core": cpu.map(|x| 100.0 * x / wall)}));
            }
            out["mode"] = json!("tokio");
            out["levels"] = json!(res);
            out["peak_rss_kernel_mib"] = json!(proc_status("VmHWM:"));
        }
        "soak" => {
            let (warm, n, every) = (p("warmup", 200), p("n", 3000), p("every", 250));
            let a = mk(&base, 0);
            for _ in 0..warm {
                a.chat(PROMPT).await.ok();
            }
            let mut samples = vec![];
            for i in 1..=n {
                a.chat(PROMPT).await.ok();
                if i % every == 0 {
                    samples.push((i as f64, proc_status("VmRSS:").unwrap_or(0.0)));
                }
            }
            let mx = samples.iter().map(|s| s.0).sum::<f64>() / samples.len() as f64;
            let my = samples.iter().map(|s| s.1).sum::<f64>() / samples.len() as f64;
            let num: f64 = samples.iter().map(|s| (s.0 - mx) * (s.1 - my)).sum();
            let den: f64 = samples.iter().map(|s| (s.0 - mx).powi(2)).sum();
            out["rss_mib_per_1000_tasks"] = json!(1000.0 * num / den);
            out["samples"] = json!(samples.iter().map(|s| json!({"tasks": s.0, "rss_mib": s.1})).collect::<Vec<_>>());
            out["tasks"] = json!(n);
        }
        other => {
            out["status"] = json!("not_applicable");
            out["reason"] = json!(format!("workload {other} not implemented for the Rust harness"));
        }
    }
    std::fs::write(opt.get("out").expect("--out"), serde_json::to_string_pretty(&out).unwrap()).unwrap();
}

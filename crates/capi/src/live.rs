//! Watch training from a browser. The server sends poses; the browser draws them,
//! so a remote machine needs no GPU and spends nothing while nobody is watching.

use learn::ppo::Stats;
use media::{html, Recording};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
struct State {
    /// Curve names; empty for a single unnamed curve.
    names: Vec<String>,
    /// Iteration and reward per step of every curve.
    rows: Vec<(usize, Vec<f32>)>,
    clip: Option<(usize, Arc<String>)>,
    seen: Option<Instant>,
    done: bool,
    /// A page heard that the training is done, and which clip was sent last.
    told: bool,
    sent: Option<usize>,
}

/// Dropping the handle leaves the page reachable until the process ends.
#[derive(Clone)]
pub struct Live {
    state: Arc<Mutex<State>>,
    pub address: SocketAddr,
}

impl Live {
    /// `at` is a port (this machine only) or an address such as `0.0.0.0:8080`.
    pub fn start(at: &str, title: &str, names: &[&str]) -> Result<Live, String> {
        let address = if at.contains(':') { at.to_string() } else { format!("127.0.0.1:{at}") };
        let listener = TcpListener::bind(&address)
            .map_err(|e| format!("cannot open the live view at {address}: {e}"))?;
        let address = listener.local_addr().map_err(|e| e.to_string())?;
        let plain = |c: &char| c.is_alphanumeric() || "_- ".contains(*c);
        let names = names.iter().map(|n| n.chars().filter(plain).collect()).collect();
        let state = Arc::new(Mutex::new(State { names, ..State::default() }));
        let live = Live { state, address };
        let (state, page) = (live.state.clone(), Arc::new(html::live_page(title)));
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (state, page) = (state.clone(), page.clone());
                std::thread::spawn(move || {
                    let _ = serve(stream, &state, &page);
                });
            }
        });
        Ok(live)
    }

    pub fn stats(&self, s: &Stats) {
        self.point(s.iteration, vec![s.reward_per_step]);
    }

    pub fn point(&self, iteration: usize, rewards: Vec<f32>) {
        self.state.lock().unwrap().rows.push((iteration, rewards));
    }

    /// Is a browser watching that has not received a clip as new as `iteration`?
    pub fn wants_clip(&self, iteration: usize) -> bool {
        let s = self.state.lock().unwrap();
        let watched = s.seen.is_some_and(|t| t.elapsed() < Duration::from_secs(10));
        watched && s.clip.as_ref().is_none_or(|c| c.0 < iteration)
    }

    pub fn clip(&self, iteration: usize, r: &Recording) {
        let data = Arc::new(html::data(r));
        self.state.lock().unwrap().clip = Some((iteration, data));
    }

    /// The process often ends right after this, and the page with it: let one that is open hear of the end first.
    pub fn done(&self) {
        self.state.lock().unwrap().done = true;
        let end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < end {
            {
                let s = self.state.lock().unwrap();
                let watched = s.seen.is_some_and(|t| t.elapsed() < Duration::from_secs(4));
                if !watched || s.told && s.clip.as_ref().is_none_or(|c| s.sent == Some(c.0)) {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn serve(mut stream: TcpStream, state: &Mutex<State>, page: &str) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let mut reader = BufReader::new(std::io::Read::take(stream.try_clone()?, 16 * 1024));
    let mut request = String::new();
    reader.read_line(&mut request)?;
    // Drain the headers, so closing the socket does not reset the connection.
    let mut line = String::new();
    while reader.read_line(&mut line)? > 2 {
        line.clear();
    }
    let path = request.split_whitespace().nth(1).unwrap_or("").to_string();
    let mut send = |status: &str, kind: &str, body: &str| {
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
             Cache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };
    if !request.starts_with("GET ") {
        return send("405 Method Not Allowed", "text/plain", "only GET is supported");
    }
    match path.as_str() {
        "/" => send("200 OK", "text/html; charset=utf-8", page),
        "/stats" => {
            let body = {
                let mut s = state.lock().unwrap();
                s.seen = Some(Instant::now());
                // Thin long histories: the plot is only a few hundred pixels wide.
                let step = s.rows.len().div_ceil(400).max(1);
                let last = s.rows.len().saturating_sub(1);
                let rows: Vec<String> = s
                    .rows
                    .iter()
                    .enumerate()
                    .filter(|(i, r)| (i % step == 0 || *i == last) && r.1.iter().all(|x| x.is_finite()))
                    .map(|(_, r)| {
                        let values: Vec<String> = r.1.iter().map(|x| x.to_string()).collect();
                        format!("[{},{}]", r.0, values.join(","))
                    })
                    .collect();
                let clip = s.clip.as_ref().map_or(-1, |c| c.0 as i64);
                format!(
                    "{{\"done\":{},\"clip\":{clip},\"names\":{:?},\"rows\":[{}]}}",
                    s.done,
                    s.names,
                    rows.join(",")
                )
            };
            send("200 OK", "application/json", &body)?;
            state.lock().unwrap().told |= body.starts_with("{\"done\":true");
            Ok(())
        }
        "/clip" => {
            let clip = state.lock().unwrap().clip.clone();
            match clip {
                Some((iteration, data)) => {
                    send("200 OK", "application/json", &data)?;
                    state.lock().unwrap().sent = Some(iteration);
                    Ok(())
                }
                None => send("404 Not Found", "text/plain", "no clip yet"),
            }
        }
        _ => send("404 Not Found", "text/plain", "not found"),
    }
}

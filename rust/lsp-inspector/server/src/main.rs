use matchit::Router;
use nonblock::NonBlockingReader;
use tiny_http::{Method, Response, Server};
use std::collections::HashMap;
use std::io::Write;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

enum Routes {
    NewSession,
    SendRequest,
    DrainResponses,
    CloseSession,
}

// Each client gets its own session with its own rust-analyzer. An LSP server
// only accepts `initialize` once, and a client may run one server per Cargo
// root, so sessions must not share a process or a response queue.
struct Session {
    process: Child,
    stdin: ChildStdin,
    stdout: NonBlockingReader<ChildStdout>,
    stderr: NonBlockingReader<ChildStderr>,
    requests: Vec<String>,
    // Raw bytes: a read can end mid UTF-8 character, so never decode here.
    responses: Vec<u8>,
    exited: bool,
}

impl Session {
    fn spawn() -> std::io::Result<Session> {
        let mut process = Command::new("rust-analyzer")
            .stdout(Stdio::piped())
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = process.stdin.take().unwrap();
        let stdout = NonBlockingReader::from_fd(process.stdout.take().unwrap())?;
        let stderr = NonBlockingReader::from_fd(process.stderr.take().unwrap())?;
        Ok(Session {
            process,
            stdin,
            stdout,
            stderr,
            requests: Vec::new(),
            responses: Vec::new(),
            exited: false,
        })
    }

    fn poll(&mut self, id: usize) {
        let mut available_stderr_data = Vec::new();
        self.stderr.read_available(&mut available_stderr_data).unwrap();
        if !available_stderr_data.is_empty() {
            println!("[{}] stderr: {:?}", id, String::from_utf8_lossy(&available_stderr_data));
        }

        let before = self.responses.len();
        self.stdout.read_available(&mut self.responses).unwrap();
        if self.responses.len() > before {
            println!("[{}] stdout: {:?}", id, String::from_utf8_lossy(&self.responses[before..]));
        }

        if !self.exited {
            if let Some(status) = self.process.try_wait().unwrap() {
                println!("[{}] rust-analyzer exited: {}", id, status);
                self.exited = true;
            }
        }
    }

    fn shutdown(mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

fn session_id(params: &matchit::Params) -> Option<usize> {
    params.get("id").and_then(|id| id.parse().ok())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let server = Server::http("0.0.0.0:8000").unwrap();

    let mut sessions: HashMap<usize, Session> = HashMap::new();
    let mut next_session_id = 1;

    let mut matcher = Router::new();
    matcher.insert("/session", Routes::NewSession).unwrap();
    matcher.insert("/session/{id}/request", Routes::SendRequest).unwrap();
    matcher.insert("/session/{id}/drain_responses", Routes::DrainResponses).unwrap();
    matcher.insert("/session/{id}/close", Routes::CloseSession).unwrap();

    println!("Listening on port 8000");
    loop {
        for (id, session) in sessions.iter_mut() {
            session.poll(*id);
        }

        let Ok(Some(mut request)) = server.recv_timeout(Duration::from_millis(1)) else {
            continue;
        };
        let url = request.url().to_string();
        let Ok(route) = matcher.at(&url) else {
            let _ = request.respond(Response::empty(404));
            continue;
        };
        let id = session_id(&route.params);

        match (route.value, request.method().clone()) {
            (Routes::NewSession, Method::Post) => match Session::spawn() {
                Ok(session) => {
                    let id = next_session_id;
                    next_session_id += 1;
                    println!("[{}] started rust-analyzer (pid {})", id, session.process.id());
                    sessions.insert(id, session);
                    let _ = request.respond(Response::from_string(id.to_string()));
                }
                Err(err) => {
                    eprintln!("Failed to start rust-analyzer: {}", err);
                    let _ = request.respond(
                        Response::from_string(format!("failed to start rust-analyzer: {}", err))
                            .with_status_code(500),
                    );
                }
            },
            (Routes::SendRequest, Method::Post) => {
                let Some(session) = id.and_then(|id| sessions.get_mut(&id)) else {
                    let _ = request.respond(Response::from_string("unknown session").with_status_code(404));
                    continue;
                };
                let mut body = String::new();
                request.as_reader().read_to_string(&mut body).unwrap();
                eprintln!("[{}] received message: {}", id.unwrap(), body);
                if let Err(err) = session.stdin.write_all(body.as_bytes()) {
                    let _ = request.respond(
                        Response::from_string(format!("rust-analyzer stdin closed: {}", err))
                            .with_status_code(410),
                    );
                    continue;
                }
                session.requests.push(body);
                let _ = request.respond(Response::empty(204));
            }
            (Routes::DrainResponses, Method::Get) => {
                let Some(session) = id.and_then(|id| sessions.get_mut(&id)) else {
                    let _ = request.respond(Response::from_string("unknown session").with_status_code(404));
                    continue;
                };
                if !session.responses.is_empty() {
                    let response = std::mem::take(&mut session.responses);
                    eprintln!("[{}] responding with: {}", id.unwrap(), String::from_utf8_lossy(&response));
                    let _ = request.respond(Response::from_data(response));
                } else if session.exited {
                    let _ = request.respond(
                        Response::from_string("rust-analyzer exited").with_status_code(410),
                    );
                } else {
                    let _ = request.respond(Response::empty(204));
                }
            }
            (Routes::CloseSession, Method::Post) => {
                let Some(session) = id.and_then(|id| sessions.remove(&id)) else {
                    let _ = request.respond(Response::from_string("unknown session").with_status_code(404));
                    continue;
                };
                println!("[{}] closing session", id.unwrap());
                session.shutdown();
                let _ = request.respond(Response::empty(204));
            }
            _ => {
                let _ = request.respond(Response::empty(405));
            }
        }
    }
}

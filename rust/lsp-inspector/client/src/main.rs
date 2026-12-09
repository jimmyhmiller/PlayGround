use std::{io::{self, Write}, thread, time::Duration};
use nonblock::NonBlockingReader;
use reqwest::blocking::Client;

const SERVER: &str = "http://localhost:8000";

// Stands in for a language server on stdio: everything the editor writes to
// our stdin goes to this session's rust-analyzer via the inspector server,
// and everything it answers comes back out on our stdout.
fn main() {
    let client = Client::new();

    // Each client is one LSP session with its own rust-analyzer.
    let session = match client.post(format!("{}/session", SERVER)).send() {
        Ok(res) if res.status().is_success() => res.text().unwrap(),
        Ok(res) => {
            eprintln!("lsp-inspector server refused session: {} {}", res.status(), res.text().unwrap_or_default());
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("Could not reach lsp-inspector server at {} (is `server` running?): {}", SERVER, e);
            std::process::exit(1);
        }
    };
    let request_url = format!("{}/session/{}/request", SERVER, session);
    let drain_url = format!("{}/session/{}/drain_responses", SERVER, session);

    let stdin = io::stdin();
    let mut stdin = NonBlockingReader::from_fd(stdin).unwrap();
    let mut available_bytes = Vec::new();
    loop {
        thread::sleep(Duration::from_millis(1));

        stdin.read_available(&mut available_bytes).unwrap();
        // The editor closed our stdin (or exited), so there is no one left to proxy for.
        if available_bytes.is_empty() && stdin.is_eof() {
            let _ = client.post(format!("{}/session/{}/close", SERVER, session)).send();
            return;
        }
        if !available_bytes.is_empty() {
            let message = String::from_utf8(available_bytes.clone()).unwrap();
            available_bytes.clear();
            match client.post(&request_url).body(message).send() {
                Ok(res) if res.status().is_success() => {}
                Ok(res) => {
                    eprintln!("Failed to send message: {} {}", res.status(), res.text().unwrap_or_default());
                    std::process::exit(1);
                }
                Err(e) => eprintln!("Failed to send message: {}", e),
            }
        }

        match client.get(&drain_url).send() {
            Ok(res) if res.status().as_u16() == 204 => {}
            Ok(res) if res.status().is_success() => {
                // LSP bodies don't end in a newline, so stdout's line buffering
                // would hold the last message back until the next one arrived.
                let mut out = io::stdout().lock();
                out.write_all(&res.bytes().unwrap()).unwrap();
                out.flush().unwrap();
            }
            Ok(res) => {
                eprintln!("Session {} ended: {} {}", session, res.status(), res.text().unwrap_or_default());
                std::process::exit(1);
            }
            Err(e) => eprintln!("Failed to drain responses: {}", e),
        }
    }
}
